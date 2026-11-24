"""Phase 2 probe builds, native scoring and suite routing. Last modified: 2026-11-24."""

import io
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest import mock

from PIL import Image

from evaluation.vqa.benchmarks.robospatial_home import NATIVE_COORDINATE_INSTRUCTION
from evaluation.vqa.core.manifest import dataset
from evaluation.vqa.core.metrics import question_records, score_rows
from evaluation.vqa.core.probes import build_probe, plan_canvas_layout
from evaluation.vqa.core.registry import BENCHMARKS, get_benchmark, select_benchmarks
from evaluation.vqa.core.runner import atomic_write, load_profile, predict_probe
from evaluation.vqa.native_probes import EXPECTED_COUNTS, mmstar_rows, whatsup_item


def png(mode="RGB", color="red"):
    buffer = io.BytesIO()
    with Image.new(mode, (8, 4), color) as image:
        image.save(buffer, format="PNG")
    return buffer.getvalue()


def spatial_split(root, split, question, answer, mask):
    import lmdb

    directory = root / split
    identity = f"robospatial_home:{split}:0"
    annotation = {"source_row": 0, "source_file": f"{split}.parquet",
                  "category": split, "question": question, "answer": answer, "mask": {"bytes": mask}}
    data = {"index": {"0": {"uuid": identity, "task_name": "robospatial_home", "num_steps": 1,
                           "source_split": split, "source_image_id": "0"}},
            "meta": {f"{identity}/camera_names": ["image"], f"{identity}/source_annotations": [annotation]},
            "labels": {f"{identity}/question_answer": [(0, [(question, answer)])]},
            "image": {f"{identity}/image/0": png()}}
    files = {}
    for component, values in data.items():
        path = directory / component
        path.mkdir(parents=True)
        with lmdb.open(str(path), map_size=1 << 20) as environment, environment.begin(write=True) as txn:
            for key, value in values.items():
                txn.put(key.encode(), pickle.dumps(value, protocol=4))
        files[f"{component}/data.mdb"] = {"bytes": (path / "data.mdb").stat().st_size}
    atomic_write(directory / "COMPLETED.json", {"status": "complete", "dataset": "robospatial_home", "split": split,
                                                "format": "single_image_vqa_v1", "images": 1, "questions": 1,
                                                "files": files})


class NativeBenchmarksTest(unittest.TestCase):
    def test_suites_and_mixed_roots(self):
        sizes = {"quick": (3, 1777), "spatial": (3, 5735), "paper_core": (8, 23446), "full": (14, 50744)}
        for suite, (count, questions) in sizes.items():
            names = select_benchmarks(suite)
            self.assertEqual((len(names), sum(BENCHMARKS[key]["kept"] for key in names)), (count, questions))
        self.assertEqual(len(select_benchmarks("all")), 11)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            profile = load_profile(checkpoint="sample.pt", result_root=root, bench="quick",
                                   new_probe_root=root / "new")
            self.assertTrue(profile["probe_root"].startswith("/horizon-bucket/"))
            self.assertTrue(profile["image_root"].startswith("/horizon-bucket/"))
            base = root / "new/robospatial_home"
            atomic_write(base / "probe_shard0.json", {"items": [{"question_id": "id"}]})
            atomic_write(base / "drops.json", {"funnel": {"kept": 1, "dropped": 0}})
            atomic_write(base / "BUILD_COMPLETED.json", {})
            self.assertEqual(dataset(profile, "robospatial_home")["image_root"], str(root / "new"))

    def test_robospatial_context_mask_accuracy_and_category_records(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            mask = Image.new("L", (4, 2))
            mask.putpixel((0, 0), 255)
            mask.save(root / "mask.png")
            items = [
                {"question_id": "c0", "category": "compatibility", "answer": "Yes", "group_id": "scene"},
                {"question_id": "c1", "category": "configuration", "answer": "No", "group_id": "scene"},
                {"question_id": "c2", "category": "context", "mask_file": "mask.png", "group_id": "scene"},
            ]
            benchmark = get_benchmark("robospatial_home")
            task = "Pinpoint several points to the left of the bowl."
            sample = {"category": "context", "question": task + NATIVE_COORDINATE_INSTRUCTION}
            self.assertEqual(benchmark.format_prompt(sample),
                             task + " Return [(x1, y1), ...] with x and y normalized to [0, 1].")
            self.assertEqual(sample["question"], task + NATIVE_COORDINATE_INSTRUCTION)
            data = {"items": items, "annotations": [], "image_root": folder, "drops": {"funnel": {"dropped": 0}}}
            rows = [{"question_id": item["question_id"], "answer": answer} for item, answer in zip(
                items, ["Yes.", "No", "[(0.10, 0.20), (0.90, 0.90)]"])]
            result = score_rows(benchmark, data, rows)
            self.assertAlmostEqual(result["accuracy"], 2.5 / 3)
            self.assertEqual(result["per_category"]["context"], {"n": 1, "accuracy": .5})
            record = list(question_records(benchmark, data, rows))[-1]
            self.assertEqual((record["group_id"], record["correct"], record["score"]), ("scene", None, .5))
            self.assertEqual(benchmark.score_prediction("[(1.1, 0.0)]", items[-1], data), (0., "unparsed"))

    def test_readonly_spatial_probe_build_runs_full_frame_context_and_grouped_score(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            splits = dict.fromkeys(EXPECTED_COUNTS["robospatial_home"], 1)
            for split in splits:
                context = split == "context"
                spatial_split(root / "assets", split, f"{split}?", "[(0.25, 0.25)]" if context else "Yes",
                              png("L", 255) if context else None)
            snapshot = {path: path.stat().st_mtime_ns for path in (root / "assets").rglob("*") if path.is_file()}
            with mock.patch.dict(EXPECTED_COUNTS, {"robospatial_home": splits}):
                report = build_probe("robospatial_home", root / "assets", root / "probes")
            self.assertEqual(report["per_category"], splits)
            self.assertEqual({path: path.stat().st_mtime_ns for path in snapshot}, snapshot)
            data = dataset({"new_probe_root": str(root / "probes")}, "robospatial_home")
            benchmark = get_benchmark("robospatial_home")
            policy = mock.Mock()

            def answer(images, questions):
                self.assertEqual([image.size for image in images], [(8, 4), (8, 4), (8, 8)])
                return ["Yes", "Yes", "[(0.25, 0.25)]"]

            policy.answer.side_effect = answer
            rows = predict_probe(policy, data["items"], data["image_root"], 3, benchmark=benchmark)
            self.assertEqual(score_rows(benchmark, data, rows)["accuracy"], 1.)
            self.assertEqual(len({item["group_id"] for item in data["items"]}), 1)

    def test_whatsup_native_choice_references_split_and_relation(self):
        source = "Choose.\nOptions:\n1. A mug to the right of a knife\n2. A mug behind a knife\nAnswer with the correct option text."
        answer = "A mug behind a knife"
        item = whatsup_item(source, answer, {"caption_options": ["A mug to the right of a knife", answer]})
        item.update(question_id="q", group_id="img", category="Controlled_Images_B", media_sha256="hash")
        benchmark = get_benchmark("whatsup")
        records = [{"question_id": "q", "answer": "2."}]
        data = {"items": [item], "annotations": [], "drops": {"funnel": {"dropped": 0}}}
        metrics = score_rows(benchmark, data, records)
        self.assertEqual(metrics["per_group"]["controlled_ab"], {"n": 1, "accuracy": 1.})
        self.assertEqual(metrics["per_relation"]["behind"]["accuracy"], 1.)
        self.assertEqual(benchmark.score_prediction(answer, item, data), (1., "fallback"))
        self.assertEqual(benchmark.score_prediction("behind", item, data), (0., "unparsed"))

    def test_mmstar_parquet_preserves_both_prompt_formats_and_scores_only_letters(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            questions = ["Color?\nOptions: A: red, B: green, C: blue, D: yellow",
                         "Hint: Give the option letter.\nQuestion: Color?\nChoices:\n(A) red\n(B) green\n(C) blue\n(D) yellow"]
            original = root / "raw/mmstar.parquet"
            original.parent.mkdir()
            pq.write_table(pa.Table.from_pylist([
                {"index": index, "question": question, "answer": "A", "category": "coarse perception",
                 "l2_category": "color", "image": {"bytes": png(), "path": None},
                 "meta_info": {"source": "bench", "split": "val", "image_path": "source.png"}}
                for index, question in enumerate(questions)]), original)
            rows = list(mmstar_rows(original))
            self.assertEqual([item["question"] for item, _, _ in rows], questions)
            benchmark = get_benchmark("mmstar")
            data = {"items": [item for item, _, _ in rows], "annotations": [], "drops": {"funnel": {"dropped": 0}}}
            predictions = [{"question_id": 0, "answer": "(A)."}, {"question_id": 1, "answer": "red"}]
            self.assertEqual(score_rows(benchmark, data, predictions)["per_category"]["coarse perception"],
                             {"n": 2, "accuracy": .5})
            with self.assertRaisesRegex(ValueError, "expected.*1500"):
                build_probe("mmstar", original, root / "probes")
            self.assertFalse((root / "probes/mmstar/BUILD_COMPLETED.json").exists())
            with mock.patch.dict(EXPECTED_COUNTS, {"mmstar": {"coarse perception": 2}}):
                self.assertEqual(build_probe("mmstar", original, root / "probes")["kept"], 2)
            self.assertEqual(len(dataset({"new_probe_root": str(root / "probes")}, "mmstar")["items"]), 2)

    def test_incompatible_canvas_is_rejected_without_truncating_or_dropping(self):
        def tokenizer(texts, *, add_special_tokens, truncation, verbose):
            self.assertFalse(add_special_tokens)
            self.assertFalse(truncation)
            self.assertIn("x" * 140, texts[1])
            return {"input_ids": [[0] * 24, [0] * 140]}

        items = [{"question_id": "short", "question": "Short?"}, {"question_id": "long", "question": "x" * 140}]
        model = {"architecture_mode": "joint_qa", "text_canvas": 128, "answer_window": 12}
        with self.assertRaisesRegex(ValueError, r"mmstar.*1/2.*long"):
            plan_canvas_layout(tokenizer, {"mmstar": {"items": items}}, model,
                               {"canvas_policy": "fixed:128", "append_short_answer": False})
        config = {"canvas_policy": "bucket", "canvas_buckets": [128], "canvas_auto_extend": True,
                  "append_short_answer": False}
        layout = plan_canvas_layout(tokenizer, {"mmstar": {"items": items}}, model, config)
        self.assertEqual([canvas for _, canvas in layout["mmstar"]], [128, 192])
        self.assertEqual(len(items[1]["question"]), 140)
