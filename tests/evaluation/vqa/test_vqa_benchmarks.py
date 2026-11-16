"""Exercise benchmark readers on CPU. Last modified: 2026-11-16."""

import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

from evaluation.vqa.benchmark.registry import BENCHMARKS
from evaluation.vqa.benchmark.probes import build_probe
from evaluation.vqa.run import predict_probe
from evaluation.vqa.benchmark.score import score_files
from evaluation.vqa.run.suite import summarize
from juice.eval.vqa_scoring import MME_COGNITION, MME_PERCEPTION


class FixtureTokenizer:
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(character) for character in text]}


class BenchmarkAdaptersTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import pyarrow as arrow
            import pyarrow.parquet as parquet
        except ImportError:
            raise unittest.SkipTest("install the eval extra for parquet benchmark fixtures")
        cls.arrow, cls.parquet = arrow, parquet
        with io.BytesIO() as buffer:
            Image.new("RGB", (8, 8), "blue").save(buffer, format="PNG")
            cls.image = {"bytes": buffer.getvalue(), "path": "sample.png"}

    def write_parquet(self, root, filename, rows):
        path = root / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        self.parquet.write_table(self.arrow.Table.from_pylist(rows), path)

    def source_fixture(self, bench, root, images, val2017):
        root.mkdir(parents=True)
        if bench == "vqav2_n1000":
            questions = [{"question_id": index, "image_id": 1, "question": "Color?"}
                         for index in range(1, 1006)]
            annotations = [{"question_id": row["question_id"], "answers": [{"answer": "blue"}] * 10,
                            "multiple_choice_answer": "blue", "answer_type": "other", "question_type": ""}
                           for row in questions]
            (root / "v2_OpenEnded_mscoco_val2014_questions.json").write_text(json.dumps({"questions": questions}))
            (root / "v2_mscoco_val2014_annotations.json").write_text(json.dumps({"annotations": annotations}))
            (images / "COCO_val2014_000000000001.jpg").write_bytes(self.image["bytes"])
            (val2017 / "000000000001.jpg").write_bytes(self.image["bytes"])
            return 1000, set()
        if bench == "pope":
            for split in ("random", "popular", "adversarial"):
                rows = [{"question_id": index, "text": question, "image": "sample.png", "label": answer}
                        for index, question, answer in ((1, "Is it red?", "yes"), (2, "Is it blue?", "no"))]
                (root / f"coco_pope_{split}.json").write_text("".join(json.dumps(row) + "\n" for row in rows))
            return 6, set()
        if bench == "mme":
            rows = [{"category": category, "image": self.image,
                     "question": question, "answer": answer}
                    for category in MME_PERCEPTION + MME_COGNITION
                    for question, answer in (("Is it red?", "yes"), ("Is it blue?", "no"))]
            self.write_parquet(root, "test-00000-of-00001.parquet", rows)
            return 28, set()
        if bench in ("okvqa", "vizwiz"):
            rows = [{"question_id": index if bench == "okvqa" else f"VizWiz_val_{index}",
                     "question": "Color?", "answers": ["blue"] * 10, "image": self.image}
                    for index in range(1, 5)]
            extra = {**rows[0], "question_id": 5 if bench == "okvqa" else "VizWiz_val_5"}
            if bench == "okvqa":
                extra["image"] = {**self.image, "path": "missing.png"}
            else:
                extra["question"] = "Long " * 100
            pattern = "val2014" if bench == "okvqa" else "val"
            self.write_parquet(root, f"{pattern}-00000-of-00001.parquet", rows + [extra])
            return 4, {"image_missing" if bench == "okvqa" else "caption_len"}
        if bench == "gqa":
            self.write_parquet(root, "testdev_balanced_images/part.parquet", [{"id": "1", "image": self.image}])
            rows = [{"id": f"testdev_{index}", "imageId": "1", "question": "Color?", "answer": "blue",
                     "types": {"structural": "query", "semantic": "color"}} for index in range(1, 5)]
            rows.append({**rows[0], "id": "testdev_5", "question": "Long " * 100})
            self.write_parquet(root, "testdev_balanced_instructions/part.parquet", rows)
            return 4, {"caption_len"}
        if bench == "mmbench":
            rows = [{"index": index, "question": "Color?", "hint": "Look.", "A": "red", "B": "blue",
                     "C": None, "D": None, "answer": "B", "image": self.image, "category": "color"}
                    for index in range(1, 5)]
            rows.append({**rows[0], "index": 5, "image": None})
            self.write_parquet(root, "dev-00000-of-00001.parquet", rows)
            return 4, {"no_image"}
        if bench == "ai2d":
            rows = [{"question_id": f"q_{index}", "question": "Color?", "options": ["red", "blue"],
                     "answer": "1", "image": self.image} for index in range(1, 5)]
            rows.append({**rows[0], "question_id": "q_5", "answer": "99"})
            self.write_parquet(root, "test-00000-of-00001.parquet", rows)
            return 4, {"bad_answer"}
        if bench == "mmmu":
            rows = [{"id": f"validation_Art_{index}", "question": "<image 1> Color?",
                     "question_type": "multiple-choice", "options": "['red', 'blue']", "answer": "B",
                     "image_1": self.image, "image_2": None} for index in range(1, 5)]
            rows.extend([{**rows[0], "id": "validation_Art_5", "image_2": self.image},
                         {**rows[0], "id": "validation_Art_6", "question_type": "open"},
                         {**rows[0], "id": "validation_Art_7", "options": "['<image 1>', 'blue']"}])
            self.write_parquet(root, "Art/validation-00000-of-00001.parquet", rows)
            return 4, {"multi_image", "not_multiple_choice", "option_has_image"}
        if bench == "scienceqa_img":
            rows = [{"question": "Color?", "hint": "Look.", "choices": ["red", "blue"],
                     "answer": 1, "image": self.image, "subject": "science"} for index in range(4)]
            rows.append({**rows[0], "image": None})
            self.write_parquet(root, "test-00000-of-00001.parquet", rows)
            return 4, {"no_image"}
        if bench == "realworldqa":
            rows = [{"question": "Color?\nA. red\nB. blue\nPlease answer directly.", "answer": "blue",
                     "image": self.image} for index in range(4)]
            rows.append({**rows[0], "question": "How many?", "answer": "3"})
            self.write_parquet(root, "test-00000-of-00001.parquet", rows)
            return 4, {"open_ended"}
        raise AssertionError(f"add a real source fixture for {bench}")

    def test_all_benchmarks_build_load_images_predict_and_score(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            images, val2017 = root / "coco/val2014", root / "coco/val2017"
            images.mkdir(parents=True)
            val2017.mkdir()
            (images / "sample.png").write_bytes(self.image["bytes"])
            (root / "metrics").mkdir()
            for bench, definition in BENCHMARKS.items():
                with self.subTest(bench=bench):
                    source = root / "raw" / bench
                    expected, reasons = self.source_fixture(bench, source, images, val2017)
                    report = build_probe(bench, source, root / "probes", tokenizer=FixtureTokenizer(),
                                         images=images if definition["image_dir"] else None,
                                         coco_val2017=val2017 if bench == "vqav2_n1000" else None,
                                         strict_counts=bench == "vqav2_n1000")
                    self.assertEqual(report["kept"], expected)
                    self.assertEqual(set(report["dropped_by_reason"]), reasons)
                    probe_dir = root / "probes" / bench
                    answer_files = []
                    policy = mock.Mock()
                    if bench in ("pope", "mme"):
                        policy.answer.side_effect = lambda images, questions: [
                            "no" if "blue" in question else "yes" for question in questions]
                    else:
                        answer = "blue" if definition["metric"] in ("accuracy", "vqa_soft_accuracy") else "B"
                        policy.answer.side_effect = lambda images, questions: [answer] * len(questions)
                    for probe_path in sorted(probe_dir.glob("probe_shard*.json")):
                        items = json.loads(probe_path.read_text())["items"]
                        self.assertTrue(items)
                        rows = predict_probe(policy, items, root, batch_size=3)
                        metadata = {"category": "vqa", "bench": bench, "checkpoint": "/fixture/model.pt",
                                    "protocol": "fixture", "probe": str(probe_path),
                                    "probe_sha256": hashlib.sha256(probe_path.read_bytes()).hexdigest()}
                        destination = root / f"{bench}_{probe_path.stem}.json"
                        destination.write_text(json.dumps({"meta": metadata, "rows": rows}))
                        answer_files.append(destination)
                    metrics = score_files(bench, probe_dir, answer_files)
                    (root / "metrics" / f"{bench}.json").write_text(json.dumps(metrics))
                    if bench == "mme":
                        self.assertEqual((metrics["perception"], metrics["cognition"]), (2000, 800))
                    else:
                        self.assertEqual(metrics["accuracy"], 1)
                        self.assertAlmostEqual(metrics["full_set_accuracy"], expected / report["total"])
                    if bench == "pope":
                        for split in ("random", "popular", "adversarial", "all"):
                            self.assertEqual(metrics["pope"][split]["f1"], 1)
            self.assertTrue(summarize(root, list(BENCHMARKS))["complete"])


if __name__ == "__main__":
    unittest.main()
