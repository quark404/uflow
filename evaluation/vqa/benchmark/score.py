"""Reuse benchmark metrics, with strict VQA coverage and separate outputs."""

import argparse
import hashlib
import json
from pathlib import Path

from evaluation.outputs import new_output
from evaluation.vqa import inference_identity
from scripts.eval.score_vqa import NAMES, score
from juice.eval.vqa_scoring import full_set_accuracy


def score_files(bench, probe_dir, answer_paths):
    documents = [json.loads(Path(path).read_text()) for path in answer_paths]
    if not documents or any(document.get("meta", {}).get("category") != "vqa" for document in documents):
        raise ValueError("use only standalone VQA receipts, not simulation or legacy inference outputs")
    versions = {inference_identity(document["meta"]) for document in documents}
    if len(versions) != 1:
        raise ValueError("do not merge different checkpoint/head/inference versions")
    rows = [row for document in documents for row in document["rows"]]
    expected = {item["question_id"] for path in Path(probe_dir).glob("probe_shard*.json")
                for item in json.loads(path.read_text())["items"]}
    actual = [row["question_id"] for row in rows]
    if not expected or len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError("answers must cover every probe question exactly once")
    for document in documents:
        metadata = document["meta"]
        if metadata.get("bench") not in (None, bench):
            raise ValueError("answer receipt belongs to another benchmark")
        if metadata.get("probe_sha256") is not None:
            probe = Path(probe_dir) / Path(metadata["probe"]).name
            if not probe.is_file() or hashlib.sha256(probe.read_bytes()).hexdigest() != metadata["probe_sha256"]:
                raise ValueError("answer receipt was generated from another probe version")
    metrics = score(bench, rows, Path(probe_dir))
    drops = json.loads((Path(probe_dir) / "drops.json").read_text())["funnel"]["dropped"]
    metrics["n_dropped"] = drops
    if "accuracy" in metrics:
        metrics["full_set_accuracy"] = full_set_accuracy(metrics["accuracy"], len(rows), drops)
    return {"category": "vqa", "bench": bench, "inference": documents[0]["meta"],
            **metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", choices=list(NAMES), required=True)
    parser.add_argument("--probe-dir", required=True)
    parser.add_argument("--answers", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    metrics = score_files(args.bench, args.probe_dir, args.answers)
    with new_output(args.out) as output:
        json.dump(metrics, output, indent=2)
    print(metrics["row"])


if __name__ == "__main__":
    main()
