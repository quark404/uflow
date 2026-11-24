"""Compare two completed VQA runs on paired questions (B minus A)."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np

from evaluation.outputs import new_output
from evaluation.vqa.core.manifest import EVAL_FIELDS
from evaluation.vqa.core.registry import select_benchmarks


def load_run(directory):
    root = Path(directory)
    if not (root / "COMPLETED.json").is_file():
        raise ValueError(f"VQA run is not complete: {root}")
    run = json.loads((root / "run.json").read_text())
    if not run.get("eval_identity") or not run.get("model_identity"):
        raise ValueError(f"VQA run lacks explicit Phase 1 identities: {root}")
    return root, run


def records(root, name):
    by_id, filtered = {}, 0
    with (root / "records" / f"{name}.jsonl").open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            qid = row["question_id"]
            if qid in by_id:
                raise ValueError(f"{name}: duplicate record for question {qid}")
            status, score, correct = row["parse_status"], row["score"], row["correct"]
            if (type(qid) not in (str, int) or type(score) not in (int, float) or not 0 <= score <= 1
                    or status not in ("ok", "fallback", "unparsed", "filtered")
                    or (correct is not None and (type(correct) is not bool or score != float(correct)))):
                raise ValueError(f"{name}: malformed score or parse status for question {qid}")
            filtered += status == "filtered"
            by_id[qid] = row
    return {qid: row for qid, row in by_id.items() if row["parse_status"] != "filtered"}, filtered


def mcnemar(first, second):
    a_only = sum(left and not right for left, right in zip(first, second))
    b_only = sum(right and not left for left, right in zip(first, second))
    discordant, low = a_only + b_only, min(a_only, b_only)
    if not discordant or a_only == b_only:
        exact = corrected = 1.
    else:
        log_mass = (math.lgamma(discordant + 1) - math.lgamma(low + 1)
                    - math.lgamma(discordant - low + 1) - discordant * math.log(2))
        tail, relative = 1., 1.
        for count in range(low, 0, -1):
            relative *= count / (discordant - count + 1)
            tail += relative
        exact = min(1., 2 * math.exp(log_mass + math.log(tail)))
        corrected = math.erfc(max(abs(a_only - b_only) - 1, 0) / math.sqrt(2 * discordant))
    return {"a_only_correct": a_only, "b_only_correct": b_only, "exact_p": exact,
            "continuity_corrected_p": corrected}


def statistics(pairs, rng, samples):
    clusters = defaultdict(list)
    for first, second in pairs:
        group = first["group_id"]
        key = ("question", first["question_id"]) if group is None else ("group", group)
        clusters[key].append(second["score"] - first["score"])
    totals = np.array([sum(values) for values in clusters.values()], dtype=np.float64)
    counts = np.array([len(values) for values in clusters.values()])
    draws = []
    for offset in range(0, samples, 32):
        indexes = rng.integers(len(counts), size=(min(32, samples - offset), len(counts)))
        draws.extend(totals[indexes].sum(axis=1) / counts[indexes].sum(axis=1))
    result = {"n": len(pairs), "n_groups": len(clusters),
              "mean_a": sum(first["score"] for first, _ in pairs) / len(pairs),
              "mean_b": sum(second["score"] for _, second in pairs) / len(pairs),
              "difference_b_minus_a": float(totals.sum() / len(pairs)),
              "cluster_bootstrap_ci95": np.quantile(draws, [.025, .975]).tolist()}
    if all(first["correct"] is not None and second["correct"] is not None for first, second in pairs):
        result["mcnemar"] = mcnemar([first["correct"] for first, _ in pairs],
                                    [second["correct"] for _, second in pairs])
    return result


def compare(model_a, model_b, benchmarks=None, *, allow_protocol_diff=False, samples=2000, seed=0):
    if samples < 1 or seed < 0:
        raise ValueError("bootstrap samples must be positive and seed nonnegative")
    root_a, run_a = load_run(model_a)
    root_b, run_b = load_run(model_b)
    identity_a, identity_b = run_a["eval_identity"], run_b["eval_identity"]
    names = select_benchmarks(benchmarks) if benchmarks else sorted(identity_a.keys() & identity_b.keys())
    if not names:
        raise ValueError("no common benchmarks to compare")
    report = {"comparison": "model_comparison", "direction": "B minus A", "bootstrap_samples": samples,
              "bootstrap_seed": seed, "model_a": run_a["model_identity"], "model_b": run_b["model_identity"],
              "benchmarks": {}}
    for name in names:
        if any(name not in identity or not EVAL_FIELDS <= set(identity[name]) or identity[name]["benchmark"] != name
               for identity in (identity_a, identity_b)):
            raise ValueError(f"{name}: both runs must have a complete eval_identity")
        first_id, second_id = identity_a[name], identity_b[name]
        diff = {key: {"a": first_id.get(key), "b": second_id.get(key)}
                for key in sorted(first_id.keys() | second_id.keys())
                if key not in first_id or key not in second_id or first_id[key] != second_id[key]}
        if diff and not allow_protocol_diff:
            raise ValueError(f"{name}: eval_identity differs in {', '.join(diff)}; not a model comparison")
        if diff:
            report["comparison"] = "protocol_contrast"
        scores_a, filtered_a = records(root_a, name)
        scores_b, filtered_b = records(root_b, name)
        pairs, categories = [], defaultdict(list)
        for qid in sorted(scores_a.keys() & scores_b.keys(), key=lambda value: (str(value), type(value).__name__)):
            pair = scores_a[qid], scores_b[qid]
            if any(pair[0][field] != pair[1][field] for field in ("group_id", "category")):
                raise ValueError(f"{name}: grouping or category differs for shared question {qid}")
            pairs.append(pair)
            categories[pair[0]["category"]].append(pair)
        if not pairs:
            raise ValueError(f"{name}: no shared scored questions")
        rng = np.random.default_rng(seed)
        report["benchmarks"][name] = {
            "comparison": "protocol_contrast" if diff else "model_comparison",
            "eval_identity": {"a": first_id, "b": second_id}, "protocol_diff": diff,
            "excluded_a": len(scores_a) - len(pairs), "excluded_b": len(scores_b) - len(pairs),
            "filtered_a": filtered_a, "filtered_b": filtered_b,
            **statistics(pairs, rng, samples),
            "categories": {key: statistics(value, rng, samples) for key, value in sorted(categories.items())},
        }
    return report


def markdown(report):
    lines = ["# VQA paired comparison (B − A)", "",
             ("**协议对照：不是模型收益。**" if report["comparison"] == "protocol_contrast"
              else "模型对照：逐题协议一致。"), "",
             f"95% CI：聚类配对 bootstrap，{report['bootstrap_samples']} 次，seed={report['bootstrap_seed']}。"
             "McNemar 按题计算，不校正组内相关性；MME 此处比较逐题分数，不比较 Accuracy+。", "",
             "| Benchmark / category | Paired n | Groups | A % | B % | Δ pp | 95% CI pp | Exact p | Corrected p |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    notes = []
    for name, result in report["benchmarks"].items():
        for label, row in [(name, result), *((f"{name} / {key}", val) for key, val in result["categories"].items())]:
            low, high = (100 * value for value in row["cluster_bootstrap_ci95"])
            test = row.get("mcnemar")
            p_values = f"{test['exact_p']:.4g} | {test['continuity_corrected_p']:.4g}" if test else "— | —"
            safe_label = label.replace("|", r"\|").replace("\n", " ")
            lines.append(f"| {safe_label} | {row['n']} | {row['n_groups']} | {100 * row['mean_a']:.2f} | "
                         f"{100 * row['mean_b']:.2f} | {100 * row['difference_b_minus_a']:+.2f} | "
                         f"[{low:+.2f}, {high:+.2f}] | {p_values} |")
        notes.append(f"- `{name}`：未配对 A/B={result['excluded_a']}/{result['excluded_b']}；"
                     f"过滤 A/B={result['filtered_a']}/{result['filtered_b']}。"
                     f" 协议差异：{', '.join(result['protocol_diff']) or '无'}。")
    return "\n".join([*lines, "", *notes, ""])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_a")
    parser.add_argument("model_b")
    parser.add_argument("--bench", help="comma-separated benchmarks; default: benchmarks shared by both runs")
    parser.add_argument("--allow-protocol-diff", action="store_true")
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    report = compare(args.model_a, args.model_b, args.bench, allow_protocol_diff=args.allow_protocol_diff,
                     samples=args.bootstrap_samples, seed=args.seed)
    root = Path(args.output_dir)
    with new_output(root / "comparison.json") as output:
        json.dump(report, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")
    text = markdown(report)
    with new_output(root / "comparison.md") as output:
        output.write(text)
    print(text)


if __name__ == "__main__":
    main()
