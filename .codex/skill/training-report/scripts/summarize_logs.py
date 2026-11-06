"""Summarize local metric records without inferring convergence or editing inputs."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics


DEFAULT_METRICS = ("loss", "loss_V", "loss_L", "loss_A", "loss_A_native")
CONFIG_KEYS = (
    "run_name", "hidden_size", "depth", "num_heads", "head_dim", "init_from",
    "batch_size", "micro_batch_size", "grad_accum_steps", "num_steps",
    "learning_rate", "warmup_steps", "max_grad_norm", "mixed_domain_cycle",
    "train_datasets", "train_dataset_samples", "trajectory_config",
    "lambda_img", "lambda_txt", "lambda_action", "action_mode", "action_dim",
    "log_every", "ckpt_every", "save_keep", "max_runtime_seconds",
)


def load_records(path):
    content = path.read_bytes()
    text = content.decode("utf-8")
    ignored = []
    try:
        document = json.loads(text)
    except json.JSONDecodeError:
        document = None
    if isinstance(document, list):
        candidates = document
    elif isinstance(document, dict):
        candidates = [document]
    else:
        candidates = []
        decoder = json.JSONDecoder()
        for line_number, line in enumerate(text.splitlines(), start=1):
            position = line.find("{")
            if position < 0:
                continue
            try:
                record, end = decoder.raw_decode(line[position:])
            except json.JSONDecodeError:
                ignored.append(line_number)
                continue
            candidates.append(record)
    records = []
    ignored_validation_records = 0
    previous_step = -1
    for record in candidates:
        if not isinstance(record, dict) or "step" not in record:
            continue
        if record.get("event") == "validation":
            ignored_validation_records += 1
            continue
        if not any(key.startswith("loss") for key in record):
            continue
        step = record["step"]
        if type(step) is not int or step < 0:
            raise ValueError("Metric steps must be nonnegative integers")
        if step <= previous_step:
            raise ValueError(f"Duplicate or decreasing step {step}; separate ranks/resume segments before analysis")
        previous_step = step
        records.append(record)
    if not records:
        raise ValueError("No step-indexed loss records found")
    return records, {"path": str(path.resolve()), "sha256": hashlib.sha256(content).hexdigest(),
                     "parsed_metric_records": len(records), "malformed_json_line_numbers": ignored,
                     "ignored_validation_records": ignored_validation_records}


def describe(records, metrics):
    if not records:
        return None
    result = {"step_range": [records[0]["step"], records[-1]["step"]],
              "observations": len(records), "metrics": {}}
    for metric in metrics:
        values = [record[metric] for record in records
                  if isinstance(record.get(metric), (int, float))
                  and not isinstance(record.get(metric), bool)
                  and math.isfinite(record[metric])]
        result["metrics"][metric] = {
            "finite_observations": len(values),
            "missing_or_nonfinite": len(records) - len(values),
            "mean": statistics.mean(values) if values else None,
            "median": statistics.median(values) if values else None,
            "std": statistics.stdev(values) if len(values) > 1 else None,
            "min": min(values) if values else None, "max": max(values) if values else None,
        }
    return result


def window_comparison(records, metrics, window):
    early, late = records[:window], records[-window:]
    disjoint = len(records) >= 2 * window
    report = {"requested_points_per_window": window, "disjoint_full_windows": disjoint,
              "early": describe(early, metrics), "late": describe(late, metrics),
              "reductions_percent": {}}
    if disjoint:
        for metric in metrics:
            first = report["early"]["metrics"][metric]
            last = report["late"]["metrics"][metric]
            if (first["finite_observations"] == window and last["finite_observations"] == window
                    and first["mean"] is not None and first["mean"] > 0):
                report["reductions_percent"][metric] = 100 * (1 - last["mean"] / first["mean"])
    return report


def summarize(records, metrics, window, warmup_steps):
    nonfinite = [{"step": record["step"], "metric": metric} for record in records
                 for metric, value in record.items()
                 if isinstance(value, (int, float)) and not isinstance(value, bool) and not math.isfinite(value)]
    return {
        "selection": describe(records, metrics), "nonfinite_metrics": nonfinite,
        "recorded_point_semantics": "Logged observations, not reconstructed unrecorded optimizer steps",
        "early_late": window_comparison(records, metrics, window),
        "post_warmup_early_late": window_comparison(
            [record for record in records if record["step"] > warmup_steps], metrics, window),
        "interpretation": "Descriptive statistics only; numerical health, convergence and ability require separate review",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--config", type=Path, help="Optional saved config.json; only allowlisted fields are exported")
    parser.add_argument("--metrics", default=",".join(DEFAULT_METRICS))
    parser.add_argument("--window", type=int, default=20, help="Logged points, not optimizer steps")
    parser.add_argument("--warmup", type=int, help="Override config warmup_steps")
    parser.add_argument("--step-min", type=int)
    parser.add_argument("--step-max", type=int)
    parser.add_argument("--samples-min", type=int)
    parser.add_argument("--samples-max", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.window < 1:
        parser.error("--window must be positive")
    if args.output.exists() or args.output.resolve() == args.log.resolve():
        parser.error("Output must be a new file, distinct from inputs")
    records, source = load_records(args.log)
    config_bytes = args.config.read_bytes() if args.config else None
    config = json.loads(config_bytes) if config_bytes is not None else {}
    metrics = tuple(metric.strip() for metric in args.metrics.split(",") if metric.strip())
    if not metrics or not any(metric in record for record in records for metric in metrics):
        parser.error("None of the requested metrics are present")
    for lower, upper in ((args.step_min, args.step_max), (args.samples_min, args.samples_max)):
        if lower is not None and upper is not None and lower > upper:
            parser.error("Minimum filter must not exceed maximum")
    for field, lower, upper in (("step", args.step_min, args.step_max),
                                ("samples_seen", args.samples_min, args.samples_max)):
        if lower is None and upper is None:
            continue
        if any(not isinstance(record.get(field), (int, float)) or isinstance(record.get(field), bool)
               or not math.isfinite(record[field]) for record in records):
            parser.error(f"Filtering requires a finite numeric {field} in every record")
        records = [record for record in records
                   if (lower is None or record[field] >= lower) and (upper is None or record[field] <= upper)]
    if not records:
        parser.error("No observations remain after filters")
    warmup = args.warmup if args.warmup is not None else config.get("warmup_steps", 0)
    if type(warmup) is not int or warmup < 0:
        parser.error("Warmup must be a nonnegative integer")
    report = summarize(records, metrics, args.window, warmup)
    report.update(generated_at=datetime.now(timezone.utc).isoformat(),
                  source=source, config={key: config[key] for key in CONFIG_KEYS if key in config},
                  warmup_steps=warmup, filters={key: getattr(args, key) for key in
                  ("step_min", "step_max", "samples_min", "samples_max")})
    if args.config:
        report["config_source"] = {"path": str(args.config.resolve()),
                                   "sha256": hashlib.sha256(config_bytes).hexdigest()}
    if (isinstance(records[-1].get("samples_seen"), (int, float))
            and math.isfinite(records[-1]["samples_seen"])):
        report["last_samples_seen"] = records[-1]["samples_seen"]
    if len(records) >= 2 and all(isinstance(record.get("elapsed_seconds"), (int, float))
                                 and math.isfinite(record["elapsed_seconds"]) for record in records):
        selected = records[-min(21, len(records)):]
        elapsed = selected[-1]["elapsed_seconds"] - selected[0]["elapsed_seconds"]
        monotonic = all(current["elapsed_seconds"] >= previous["elapsed_seconds"]
                        for previous, current in zip(records, records[1:]))
        if not monotonic:
            report["elapsed_warning"] = "Elapsed time decreased; recent throughput suppressed until segments are separated"
        elif elapsed > 0:
            report["recent_elapsed_seconds_per_step"] = elapsed / (selected[-1]["step"] - selected[0]["step"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(args.output), "observations": len(records),
                      "step_range": report["selection"]["step_range"], "nonfinite_count": len(report["nonfinite_metrics"])}))


if __name__ == "__main__":
    main()
