import json
import math
import statistics
import sys
from pathlib import Path


PHASES = (
    "cpu_data_wait_trajectory_seconds",
    "cpu_data_wait_vqa_seconds",
    "cpu_prepare_window_seconds",
    "cuda_encode_seconds",
    "cuda_forward_loss_seconds",
    "cuda_backward_no_sync_seconds",
    "cuda_backward_sync_seconds",
    "cuda_optimizer_seconds",
)
WINDOWS = ((11, 50), (51, 100), (101, 200), (105, 200), (11, 200))


def records(path):
    if not path.exists():
        return []
    values = []
    with path.open() as stream:
        for line in stream:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict):
                values.append(record)
    return values


def stats(values):
    if not values:
        return None
    ordered = sorted(values)
    return {
        "count": len(ordered),
        "mean": statistics.mean(ordered),
        "median": statistics.median(ordered),
        "p95": ordered[math.ceil(0.95 * len(ordered)) - 1],
    }


def summarize(run_dir):
    steps = [record for record in records(run_dir / "log.jsonl")
             if "step" in record and "last_step_seconds" in record]
    steps_by_number = {record["step"]: record for record in steps}
    profiles = [record for record in records(run_dir / "console.log")
                if record.get("event") == "step_profile"]
    exit_path = run_dir / "process_exit.json"
    result = {
        "exit": json.loads(exit_path.read_text()) if exit_path.exists() else None,
        "last_step": max((record["step"] for record in steps), default=0),
        "loss_and_grad_finite": all(
            isinstance(record.get(key), (int, float)) and math.isfinite(record[key])
            for record in steps for key in ("loss", "grad_norm")
        ) if steps else None,
        "peak_allocated_gib": max((record.get("peak_allocated_gib", 0) for record in steps), default=None),
        "windows": {},
    }
    for first, last in WINDOWS:
        window_steps = [record for record in steps if first <= record["step"] <= last]
        window_profiles = [record for record in profiles if first <= record["step"] <= last]
        phase_names = sorted({
            name for record in window_profiles for name in record
            if name.startswith(("cpu_", "cuda_")) and name.endswith("_seconds")
        })
        window = {
            "step_seconds": stats([record["last_step_seconds"] for record in window_steps]),
            "phase_samples": len(window_profiles),
            "phase_means": {
                phase: statistics.mean(record[phase] for record in window_profiles if phase in record)
                for phase in phase_names
            },
        }
        previous, final = steps_by_number.get(first - 1), steps_by_number.get(last)
        if (len(window_steps) == last - first + 1 and previous and final
                and "elapsed_seconds" in previous and "elapsed_seconds" in final):
            elapsed = final["elapsed_seconds"] - previous["elapsed_seconds"]
            window["wall_seconds_per_step"] = elapsed / len(window_steps)
            if elapsed > 0 and "samples_seen" in previous and "samples_seen" in final:
                window["wall_samples_per_second"] = (
                    final["samples_seen"] - previous["samples_seen"]) / elapsed
        result["windows"][f"{first}-{last}"] = window
    return result


def number(value):
    return "-" if value is None else f"{value:.3f}"


def main():
    group_root = Path(sys.argv[1])
    output_name = sys.argv[2] if len(sys.argv) > 2 else "summary"
    results = {}
    for directory in sorted(group_root.iterdir()):
        if not directory.is_dir():
            continue
        runs = sorted(directory.glob("micro64_accum*_200_bucket"))
        for run_dir in runs:
            if run_dir.is_dir():
                name = directory.name if len(runs) == 1 else f"{directory.name}/{run_dir.name}"
                results[name] = summarize(run_dir)
    (group_root / f"{output_name}.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    lines = [
        "# H20 200-step comparison",
        "",
        "Times are in seconds. Step times exclude initialization, first-step compilation and later logging overhead.",
        "Wall time includes per-step logging and profiling overhead between recorded steps, not initialization.",
        "Phase values are per-phase maxima across ranks and may overlap; they must not be added.",
        "",
        "| experiment | exit | steps | window | mean | wall/step | samples/s wall | median | p95 | traj wait | VQA wait | CPU prep | encode | forward | backward no_sync | backward sync | optimizer | phase samples | finite loss/grad | peak GiB |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for name, result in results.items():
        for window_name, window in result["windows"].items():
            timings = window["step_seconds"] or {}
            phases = window["phase_means"]
            status = result["exit"]["exit_code"] if result["exit"] else "running"
            row = [
                name, str(status), str(result["last_step"]), window_name,
                number(timings.get("mean")), number(window.get("wall_seconds_per_step")),
                number(window.get("wall_samples_per_second")),
                number(timings.get("median")), number(timings.get("p95")),
                *(number(phases.get(phase)) for phase in PHASES),
                str(window["phase_samples"]), str(result["loss_and_grad_finite"]),
                number(result["peak_allocated_gib"]),
            ]
            lines.append("| " + " | ".join(row) + " |")
    (group_root / f"{output_name}.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
