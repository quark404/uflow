"""Summarize explicit simulator episode receipts, not training loss or VQA."""

import argparse
import json
from pathlib import Path

from evaluation.outputs import new_output
from evaluation.simulation.metrics import summarize_episodes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", nargs="+", required=True, help="JSONL episode receipts of one benchmark")
    parser.add_argument("--expected-episodes", type=int, required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for path in args.episodes for line in Path(path).read_text().splitlines() if line.strip()]
    result = summarize_episodes(rows, expected_episodes=args.expected_episodes)
    with new_output(args.out) as output:
        json.dump(result, output, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
