"""Reuse benchmark metrics, with strict VQA coverage and separate outputs."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from evaluation.outputs import new_output
from evaluation.vqa import inference_identity
from evaluation.vqa.core.base import StratifiedBenchmark
from evaluation.vqa.core.registry import protocol_scope
from juice.eval.vqa_scoring import (
    full_set_accuracy, mcq_accuracy, mme_scores, parse_mcq_with_status, pope_metrics, vqa_accuracy, vqa_item_accuracy,
)


def score_rows(benchmark, data, rows, *, records=None):
    expected = [item["question_id"] for item in data["items"]]
    actual = [row["question_id"] for row in rows]
    if (not expected or len(expected) != len(set(expected))
            or len(actual) != len(set(actual)) or set(actual) != set(expected)):
        raise ValueError("answers must cover every probe question exactly once")
    metrics = benchmark.compute_metrics(rows, data)
    metrics["row"] = benchmark.format_metrics(metrics)
    drops = data["drops"]["funnel"]["dropped"]
    metrics["n_dropped"] = drops
    scope = data["drops"].get("protocol_scope") or protocol_scope(benchmark.key, data["drops"]["funnel"])
    if scope is not None:
        metrics["protocol_scope"] = scope
    if "accuracy" in metrics:
        metrics["full_set_accuracy"] = full_set_accuracy(metrics["accuracy"], len(rows), drops)
        metrics["accuracy_percent"] = 100 * metrics["accuracy"]
        metrics["full_set_accuracy_percent"] = 100 * metrics["full_set_accuracy"]
    if any("canvas_bucket" in row for row in rows):
        groups = defaultdict(list)
        for record in records if records is not None else question_records(benchmark, data, rows):
            if record["parse_status"] != "filtered":
                groups[record["canvas_bucket"]].append(record["score"])
        metrics["by_canvas_bucket"] = {str(bucket): {"n": len(scores), "accuracy": sum(scores) / len(scores)}
                                       for bucket, scores in sorted(groups.items())}
    return metrics


def question_records(benchmark, data, rows):
    """Keep the original aggregate scorer and expose its question-level contributions."""
    metric = benchmark.definition["metric"]
    annotations = {row["question_id"]: row for row in data["annotations"]}
    predictions = {row["question_id"]: row for row in rows}

    def metadata(item, annotation):
        image = item.get("image_file")
        image_id = item.get("image_id")
        if benchmark.key != "vqav2_n1000" and image_id == item["question_id"]:
            image_id = None
        group = next((value for value in (item.get("group_id"), item.get("scene_id"),
                                         item.get("circular_group"), annotation.get("image_id"), image_id, image)
                      if value is not None), None)
        category = (item.get("category") or item.get("relation") or annotation.get("answer_type")
                    or annotation.get("question_type") or "uncategorized")
        if metric == "mme_perception_cognition" and image:
            category = Path(image).name.split("__", 1)[0]
            group = image
        return {"question_id": item["question_id"], "group_id": group, "category": str(category)}

    for item in data["items"]:
        qid = item["question_id"]
        row = predictions[qid]
        prediction = row["answer"]
        record = {**metadata(item, annotations.get(qid, {})), "prediction": prediction,
                  **{field: row[field] for field in ("canvas_bucket", "prompt_tokens") if field in row}}
        annotation = annotations.get(qid, {})
        status = "ok" if prediction.strip() else "unparsed"
        if isinstance(benchmark, StratifiedBenchmark):
            score, status = benchmark.score_prediction(prediction, item, data)
            correct = score == 1. if benchmark.is_binary(item) else None
            audit = {field: item[field] for field in ("relation", "source_split", "original_split",
                                                     "media_origin", "media_sha256", "l2_category")
                     if field in item}
            yield {**record, **audit, "score": float(score),
                   "correct": correct, "parse_status": status}
            continue
        if metric == "letter_accuracy":
            letter, status = parse_mcq_with_status(prediction, int(item["n_options"]), item["options"])
            score = float(letter == str(item["answer_letter"]).upper())
        elif metric == "mme_perception_cognition":
            score = vqa_item_accuracy(prediction, [str(item["answer"]).lower()] * 10)
        else:
            score = vqa_item_accuracy(prediction, [ref["answer"] for ref in annotation["answers"]])
            if benchmark.key == "pope" and prediction.strip().lower().rstrip(".") not in ("yes", "no"):
                status = "unparsed"
        yield {**record, "score": float(score),
               "correct": None if metric == "vqa_soft_accuracy" else score == 1., "parse_status": status}
    for item in data["drops"].get("drops", []):
        yield {**metadata(item, annotations.get(item["question_id"], {})), "prediction": None,
               "score": 0., "correct": None, "parse_status": "filtered",
               **({"drop_reason": item["reason"]} if "reason" in item else {})}


def score_files(bench, probe_dir, answer_paths):
    from evaluation.vqa.core.registry import get_benchmark

    documents = [json.loads(Path(path).read_text()) for path in answer_paths]
    if not documents or any(document.get("meta", {}).get("category") != "vqa" for document in documents):
        raise ValueError("use only standalone VQA receipts, not simulation or legacy inference outputs")
    versions = {inference_identity(document["meta"]) for document in documents}
    if len(versions) != 1:
        raise ValueError("do not merge different checkpoint/head/inference versions")
    rows = [row for document in documents for row in document["rows"]]
    directory = Path(probe_dir)
    benchmark = get_benchmark(bench)
    items = benchmark.load_probe_directory(directory)
    if any(document["meta"].get("bench") not in (None, bench) for document in documents):
        raise ValueError("answer receipt belongs to another benchmark")
    annotation_path = directory / "annotations.json"
    references = {"items": items, "annotations": [], "drops": {}, "image_root": str(directory.parent)}
    if annotation_path.is_file():
        references["annotations"] = json.loads(annotation_path.read_text())["annotations"]
    drops_path = directory / "drops.json"
    if drops_path.is_file():
        references["drops"] = json.loads(drops_path.read_text())
    metrics = score_rows(benchmark, references, rows)
    return {"category": "vqa", "bench": bench, "inference": documents[0]["meta"],
            **metrics}


def main():
    from evaluation.vqa.core.registry import registered_benchmarks

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", choices=list(registered_benchmarks()), required=True)
    parser.add_argument("--probe-dir", required=True)
    parser.add_argument("--answers", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--diagnostics", nargs="+")
    parser.add_argument("--jsonl-out")
    args = parser.parse_args()
    if args.jsonl_out and not args.diagnostics:
        parser.error("--jsonl-out requires --diagnostics")
    metrics = score_files(args.bench, args.probe_dir, args.answers)
    if args.jsonl_out:
        answer_docs = [json.loads(Path(path).read_text()) for path in args.answers]
        diagnostic_docs = [json.loads(Path(path).read_text()) for path in args.diagnostics]
        if (len(answer_docs) != len(diagnostic_docs)
                or any(answer["meta"] != diagnostic["meta"]
                       for answer, diagnostic in zip(answer_docs, diagnostic_docs))):
            parser.error("diagnostics must belong to the corresponding answer shards")
        answers = [row for document in answer_docs for row in document["rows"]]
        diagnostics = [row for document in diagnostic_docs for row in document["rows"]]
        by_id = {row["question_id"]: row for row in diagnostics}
        if (len(diagnostics) != len(answers) or len(by_id) != len(answers)
                or set(by_id) != {row["question_id"] for row in answers}):
            parser.error("diagnostics must cover every answer exactly once")
        with new_output(args.jsonl_out) as output:
            for row in answers:
                output.write(json.dumps({**by_id[row["question_id"]], **row}, ensure_ascii=False) + "\n")
    with new_output(args.out) as output:
        json.dump(metrics, output, indent=2)
    print(metrics["row"])


if __name__ == "__main__":
    main()
