"""Reuse benchmark metrics, with strict VQA coverage and separate outputs."""

import argparse
import json
from pathlib import Path

from evaluation.outputs import new_output
from evaluation.vqa import inference_identity
from juice.eval.vqa_scoring import (
    full_set_accuracy, mcq_accuracy, mme_scores, pope_metrics, vqa_accuracy, vqa_item_accuracy,
)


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
    expected = [item["question_id"] for item in items]
    actual = [row["question_id"] for row in rows]
    if (not expected or len(expected) != len(set(expected))
            or len(actual) != len(set(actual)) or set(actual) != set(expected)):
        raise ValueError("answers must cover every probe question exactly once")
    if any(document["meta"].get("bench") not in (None, bench) for document in documents):
        raise ValueError("answer receipt belongs to another benchmark")
    annotation_path = directory / "annotations.json"
    references = {"items": items}
    if annotation_path.is_file():
        references["annotations"] = json.loads(annotation_path.read_text())["annotations"]
    metrics = benchmark.compute_metrics(rows, references)
    metrics["row"] = benchmark.format_metrics(metrics)
    drops = json.loads((directory / "drops.json").read_text())["funnel"]["dropped"]
    metrics["n_dropped"] = drops
    if "accuracy" in metrics:
        metrics["full_set_accuracy"] = full_set_accuracy(metrics["accuracy"], len(rows), drops)
        metrics["accuracy_percent"] = 100 * metrics["accuracy"]
        metrics["full_set_accuracy_percent"] = 100 * metrics["full_set_accuracy"]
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
