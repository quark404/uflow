"""Complete VQAv2 test-dev submissions; this benchmark has no public local score."""

import argparse
import json
from pathlib import Path

from evaluation.outputs import new_output


def make_submission(rows, questions):
    identifiers = [int(row["question_id"]) for row in rows]
    if len(identifiers) != len(set(identifiers)) or set(identifiers) != set(questions["testdev"]):
        raise ValueError("test-dev answers must cover all test-dev questions exactly once")
    if (len(set(questions["test"])) != len(questions["test"])
            or not set(questions["testdev"]) <= set(questions["test"])):
        raise ValueError("inconsistent official test2015 and test-dev question IDs")
    answers = {int(row["question_id"]): str(row["answer"]).strip() for row in rows}
    return [{"question_id": question_id, "answer": answers.get(question_id, "")}
            for question_id in questions["test"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--answers", nargs="+", required=True)
    parser.add_argument("--questions", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    documents = [json.loads(Path(path).read_text()) for path in args.answers]
    if any(document.get("meta", {}).get("bench") != "vqav2_testdev"
           or document.get("meta", {}).get("category") != "vqa" for document in documents):
        raise ValueError("use only VQAv2 test-dev VQA prediction receipts")
    rows = [row for document in documents for row in document["rows"]]
    root = Path(args.questions)
    questions = {name: [int(question["question_id"]) for question in json.loads(
        (root / f"v2_OpenEnded_mscoco_{split}_questions.json").read_text())["questions"]]
        for name, split in (("testdev", "test-dev2015"), ("test", "test2015"))}
    if len(questions["testdev"]) != 107394 or len(questions["test"]) != 447793:
        raise ValueError("official VQAv2 question-file counts differ from the reference")
    result = make_submission(rows, questions)
    with new_output(args.out) as output:
        json.dump(result, output)
    print(f"wrote {len(result)} test2015 entries; local test-dev score is unavailable")


if __name__ == "__main__":
    main()
