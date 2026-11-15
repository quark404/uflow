"""Report observed training loss trends without claiming validation convergence."""

import argparse
import json
import math
from pathlib import Path
import statistics


TASKS = ("vqa_answer", "action_policy", "goal_prediction", "world_model", "joint_va")


def read_json(path, default):
    return json.loads(path.read_text()) if path.exists() else default


def read_records(path):
    records = []
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def metric_comparison(early, late, metric):
    task = metric.removeprefix("loss_task_") if metric.startswith("loss_task_") else None
    groups = []
    for records in (early, late):
        values = [record[metric] for record in records if metric in record
                  and math.isfinite(record[metric]) and (task is None or record.get(f"rows_{task}", 0) > 0)
                  and (metric not in ("loss_A_native", "loss_A_padding") or record.get("active_A", 0) > 0)]
        groups.append(values)
    if any(len(values) < 20 for values in groups):
        return {"status": "insufficient_observations", "observations": [len(values) for values in groups]}
    early_values, late_values = groups
    first_mean, last_mean = statistics.mean(early_values), statistics.mean(late_values)
    first_median, last_median = statistics.median(early_values), statistics.median(late_values)
    ratio = last_mean / first_mean if first_mean > 0 else None
    if ratio is not None and ratio <= 0.9 and last_median < first_median:
        status = "decreasing"
    elif ratio is not None and ratio >= 1.1 and last_median > first_median:
        status = "increasing"
    else:
        status = "mixed_or_flat"
    return {"status": status, "early_mean": first_mean, "late_mean": last_mean,
            "early_median": first_median, "late_median": last_median,
            "late_over_early_mean": ratio, "observations": [len(values) for values in groups]}


def assess(run_root):
    config = read_json(run_root / "train/config.json", {})
    records = read_records(run_root / "train/log.jsonl")
    events = read_records(run_root / "console.log")
    result = read_json(run_root / "train/result.json", {})
    process = read_json(run_root / "process_exit.json", {})
    invalid = [{"step": record.get("step"), "metric": key} for record in records
               for key, value in record.items() if isinstance(value, (int, float)) and not math.isfinite(value)]
    warmup = config.get("warmup_steps", 100)
    after_warmup = [record for record in records if record["step"] > warmup]
    early, late = (after_warmup[:100], after_warmup[-100:]) if len(after_warmup) >= 200 else ([], [])
    metrics = ("loss", "loss_vqa", "loss_trajectory", "loss_A_native", "loss_A_padding",
               *(f"loss_task_{task}" for task in TASKS))
    comparisons = {metric: metric_comparison(early, late, metric) for metric in metrics}
    complete = bool(result) and result.get("reason") == "num_steps" and result.get("step") == config.get("num_steps")
    if process.get("exit_code", 0) != 0:
        status = "failed"
    elif invalid:
        status = "nonfinite_metrics"
    elif complete:
        status = "completed"
    elif process or result:
        status = "incomplete"
    else:
        status = "running_or_not_started"
    preparation = [event for event in events if "mixed_vqa_sources" in event or "trajectory_tasks" in event
                   or event.get("event") in ("data_filtered_before_cuda", "training_ready")]
    vqa = next((event["mixed_vqa_sources"] for event in events if "mixed_vqa_sources" in event), [])
    trajectory = next((event["trajectory_tasks"] for event in events if "trajectory_tasks" in event), {})
    timings = [record["last_step_seconds"] for record in records if math.isfinite(record.get("last_step_seconds", math.nan))]
    exposures = {key: sum(record.get(key, 0) for record in records) for key in records[-1] if key.startswith("rows_")} if records else {}
    windows = []
    for start in range(0, len(records), 100):
        selected = records[start:start + 100]
        window = {"first_step": selected[0]["step"], "last_step": selected[-1]["step"], "logged_steps": len(selected)}
        for metric in ("loss", "loss_vqa", "loss_trajectory"):
            values = [record[metric] for record in selected if metric in record and math.isfinite(record[metric])]
            window[metric] = statistics.mean(values) if values else None
        windows.append(window)
    return {
        "status": status, "result": result, "process": process,
        "scope": "Full configured candidate pools; sampled training-loss trend only, not a full epoch or held-out evaluation.",
        "convergence_established": False,
        "criterion": "After warmup: first 100 versus last 100 disjoint logged steps; decreasing requires mean >=10% lower and median lower; each metric needs >=20 observations per window.",
        "task_caveat": "Task metrics exclude steps where that task is absent; comparisons are unweighted step means, not corpus token means.",
        "logged_steps": len(records), "last_step": records[-1]["step"] if records else 0,
        "window_steps": {"early": [record["step"] for record in early], "late": [record["step"] for record in late]},
        "mean_step_seconds": statistics.mean(timings) if timings else None,
        "median_step_seconds": statistics.median(timings) if timings else None,
        "loop_seconds_per_step_including_checkpoints": records[-1].get("sec_per_step") if records else None,
        "peak_allocated_gib": max((record.get("peak_allocated_gib", 0) for record in records), default=0),
        "peak_reserved_gib": max((record.get("peak_reserved_gib", 0) for record in records), default=0),
        "samples_seen": records[-1].get("samples_seen", 0) if records else 0,
        "full_vqa_scan_completed": bool(vqa) and len(vqa) == 5 and all(source.get("complete_scan") for source in vqa),
        "selected_vqa_pairs": sum(source.get("selected", 0) for source in vqa),
        "trajectory_summary": trajectory,
        "abc_language_losses_zero": bool(records) and all(record.get(f"loss_task_{task}_L") == 0
                                                           for record in records for task in TASKS if task != "vqa_answer"),
        "exposures": exposures, "nonfinite_metrics": invalid, "loss_comparisons": comparisons,
        "loss_windows": windows,
        "preparation": preparation,
        "checkpoints": [str(path) for path in sorted((run_root / "train/checkpoints").glob("*.pt"))],
    }


def markdown(report):
    lines = ["# 999M Docker 全量训练检查", "", f"- 状态：`{report['status']}`；完成步数：{report['last_step']}。",
             f"- 五源 VQA 全量扫描完成：{report['full_vqa_scan_completed']}；过滤后问答：{report['selected_vqa_pairs']}。",
             f"- 累计曝光：{report['samples_seen']}；不代表不同样本数或完整 epoch。",
             f"- 单步均值：{report['mean_step_seconds']} 秒；峰值 allocated：{report['peak_allocated_gib']:.2f} GiB。",
             "- 比较 warmup 后最早 100 步与最后 100 步；两段不能重叠。",
             "- 均值下降至少 10% 且中位数下降才记 decreasing；无该任务的 step 不计入该任务比较。",
             "- 这里只检查随机采样训练损失趋势，未做固定噪声验证集评估，不能宣布完整收敛。", "",
             "| 指标 | 前段均值 | 后段均值 | 后/前 | 趋势 |", "|---|---:|---:|---:|---|"]
    for metric, comparison in report["loss_comparisons"].items():
        if "early_mean" not in comparison:
            lines.append(f"| {metric} | — | — | — | 样本不足 |")
        else:
            ratio = comparison["late_over_early_mean"]
            ratio_text = f"{ratio:.3f}" if ratio is not None else "—"
            lines.append(f"| {metric} | {comparison['early_mean']:.5f} | {comparison['late_mean']:.5f} | {ratio_text} | {comparison['status']} |")
    lines += ["", "## 每 100 步均值", "", "| 步数 | 总损失 | VQA | 轨迹 |", "|---|---:|---:|---:|"]
    for window in report["loss_windows"]:
        values = [f"{window[metric]:.5f}" if window[metric] is not None else "—"
                  for metric in ("loss", "loss_vqa", "loss_trajectory")]
        lines.append(f"| {window['first_step']}–{window['last_step']} | {' | '.join(values)} |")
    lines += ["", "全量过滤统计、实际任务曝光、失败状态与 checkpoint 路径见同目录 `assessment.json`。"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    if run_root.is_relative_to("/horizon-bucket"):
        parser.error("Reports must not be written to bucket")
    report = assess(run_root)
    (run_root / "assessment.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (run_root / "assessment.md").write_text(markdown(report))
    print(json.dumps({key: report[key] for key in ("status", "last_step", "samples_seen", "mean_step_seconds")}))


if __name__ == "__main__":
    main()
