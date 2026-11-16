"""Create a compact, self-contained report from one training run's original logs."""

import argparse
from collections import deque
import json
import math
from pathlib import Path
import re
import shutil
from statistics import mean, median
import warnings


def read_series(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    steps = [row["step"] for row in rows]
    if steps != sorted(set(steps)) or any(not math.isfinite(row["loss"]) for row in rows):
        raise ValueError(f"{path}: resolve duplicate/resumed steps or nonfinite loss before reporting")
    return rows


def compare_windows(rows, end, width):
    before = [row for row in rows if end - 2 * width < row["step"] <= end - width]
    after = [row for row in rows if end - width < row["step"] <= end]
    if not before or not after:
        return None
    earlier, later = mean(row["loss"] for row in before), mean(row["loss"] for row in after)
    return {"before_interval": [end - 2 * width, end - width], "after_interval": [end - width, end],
            "before_points": len(before), "after_points": len(after),
            "before_mean": earlier, "after_mean": later, "absolute_drop": earlier - later,
            "drop_percent": 100 * (earlier - later) / earlier if earlier else None}


def trailing_mean(rows, *, steps=None, points=None):
    selected, total, result = deque(), 0.0, []
    for row in rows:
        selected.append(row)
        total += row["loss"]
        while ((steps is not None and selected[0]["step"] <= row["step"] - steps)
               or (points is not None and len(selected) > points)):
            total -= selected.popleft()["loss"]
        result.append(total / len(selected))
    return result


def segments(rows):
    if len(rows) < 3:
        return [rows] if rows else []
    gaps = [after["step"] - before["step"] for before, after in zip(rows, rows[1:])]
    threshold = 3 * median(gaps)
    result, current = [], [rows[0]]
    for gap, row in zip(gaps, rows[1:]):
        if gap > threshold:
            result.append(current)
            current = []
        current.append(row)
    result.append(current)
    return result


def plot_trend(rows, path, tag, source, warmup=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    end = rows[-1]["step"]
    is_validation = tag.startswith("validation/")
    smoothing = "3-check trailing mean" if is_validation else "1k-step trailing mean"
    for axis, title in zip(axes, ("Full run", "Last 10k steps")):
        for index, chunk in enumerate(segments(rows)):
            steps = [row["step"] for row in chunk]
            smoothed = trailing_mean(chunk, points=3) if is_validation else trailing_mean(chunk, steps=1000)
            axis.plot(steps, [row["loss"] for row in chunk], ".", color="gray", alpha=0.35,
                      markersize=2, label="recorded" if index == 0 else None)
            axis.plot(steps, smoothed, color="#1768ac", linewidth=1.3,
                      label=smoothing if index == 0 else None)
        axis.set(xlabel="Optimizer step", ylabel=tag, title=title)
        if 0 < warmup < end:
            axis.axvline(warmup, color="#bd7400", linestyle=":", label="warmup ends")
        axis.grid(alpha=0.2)
        axis.legend(fontsize=7)
    if end > 0:
        axes[1].set_xlim(max(0, end - 10000), end)
        tail = [row["loss"] for row in rows if row["step"] >= end - 10000]
        if tail:
            low, high = min(tail), max(tail)
            margin = max((high - low) * 0.15, abs(high) * 0.02, 1e-9)
            axes[1].set_ylim(low - margin, high + margin)
    figure.suptitle(f"{tag} ({source}, {len(rows)} recorded points)", fontsize=10)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def log_trends(train, validation):
    groups = {
        "lr": "optim", "grad_norm": "optim",
        "sec_per_step": "performance", "last_step_seconds": "performance",
        "samples_per_second": "performance", "elapsed_seconds": "performance",
        "validation_seconds": "performance", "samples_seen": "performance",
        "peak_allocated_gib": "memory", "peak_reserved_gib": "memory",
    }
    trends = {}

    def add(tag, step, value, source):
        if type(value) not in (int, float):
            return
        if not math.isfinite(value):
            raise ValueError(f"{source}: nonfinite value for {tag} at step {step}")
        trends.setdefault(tag, {"source": source, "rows": []})["rows"].append({"step": step, "loss": value})

    for row in train:
        for name, value in row.items():
            if name != "step":
                add(f"{groups.get(name, 'train')}/{name}", row["step"], value, "log.jsonl")
    for row in validation:
        for name, value in row.items():
            if name not in ("step", "domains"):
                add(f"validation/{name}", row["step"], value, "validation.jsonl")
        for domain, metrics in row.get("domains", {}).items():
            for name, value in metrics.items():
                add(f"validation/{domain}/{name}", row["step"], value, "validation.jsonl")
    return trends


def event_trends(directory):
    if not directory or not directory.is_dir() or not list(directory.glob("events.out.tfevents.*")):
        return {}
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        from tensorboard.util import tensor_util
    except ImportError:
        warnings.warn("TensorBoard is unavailable; using original JSONL logs")
        return {}
    accumulator = EventAccumulator(str(directory), size_guidance={"scalars": 0, "tensors": 0})
    accumulator.Reload()
    tags = accumulator.Tags()
    result = {}
    for kind in ("scalars", "tensors"):
        for tag in tags.get(kind, []):
            if tag in result:
                continue
            events = accumulator.Scalars(tag) if kind == "scalars" else accumulator.Tensors(tag)
            rows = []
            for event in events:
                value = event.value if kind == "scalars" else tensor_util.make_ndarray(event.tensor_proto)
                if kind == "tensors":
                    if value.size != 1 or value.dtype.kind not in "iuf":
                        continue
                    value = value.item()
                if not math.isfinite(value):
                    raise ValueError(f"{directory}: nonfinite value for {tag} at step {event.step}")
                row = {"step": event.step, "loss": float(value)}
                if rows and row == rows[-1]:
                    continue
                rows.append(row)
            steps = [row["step"] for row in rows]
            if steps != sorted(set(steps)):
                raise ValueError(f"{directory}: resolve duplicate/resumed steps for {tag} before reporting")
            if rows:
                result[tag] = {"source": "tensorboard", "rows": rows}
    return result


def trend_path(tag):
    parts = [re.sub(r"[^a-zA-Z0-9_.-]", "_", part) for part in tag.split("/")]
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"invalid scalar tag: {tag}")
    return Path("trends").joinpath(*parts[:-1], parts[-1] + ".png")


def report_tags(trends, validation):
    tags = []
    for modality in "VLA":
        name = f"train/loss_{modality}"
        tags.append((name, name if name in trends else None))
    for modality in "VLA":
        suffix = f"/loss_{modality}"
        selected = sorted(tag for tag in trends if tag.startswith("validation/") and tag.endswith(suffix))
        fallback = []
        if (modality in "VA" and f"validation/loss_{modality}" not in selected
                and f"validation/trajectory/loss_{modality}" not in selected):
            fallback.append(f"validation/trajectory/loss_target_{modality}")
        if modality == "L" and not selected:
            fallback.append("validation/vqa/loss_target_L")
        if (modality == "V" and not any(tag in selected for tag in
                                        ("validation/image_text/loss_V", "validation/vqa/loss_V"))
                and any(any(row.get("domains", {}).get("vqa", {}).get(f"rows_{task}", 0)
                            for task in ("caption_joint", "caption_t2i")) for row in validation)):
            fallback.append("validation/vqa/loss_target_V")
        selected.extend(tag for tag in fallback if tag in trends)
        tags.extend((tag, tag) for tag in selected)
        if not selected:
            tags.append((f"validation/loss_{modality}", None))
    return tags


def window_text(window):
    if window is None:
        return "数据不足"
    change = f"{window['drop_percent']:+.2f}%" if window["drop_percent"] is not None else "前均值为零"
    return (f"{window['before_mean']:.6g}→{window['after_mean']:.6g} "
            f"({window['before_points']}/{window['after_points']})；{change}")


def phase_means(rows, end):
    width = max(1, math.ceil(end / 12))
    if end >= 12000:
        width = math.ceil(width / 1000) * 1000
    result = []
    for start in range(0, max(end, 1), width):
        stop = min(start + width, end)
        values = [row["loss"] for row in rows
                  if (row["step"] > start or start == 0 and row["step"] == 0) and row["step"] <= stop]
        result.append({"start": start, "end": stop, "points": len(values),
                       "mean": mean(values) if values else None})
    return result


def phase_text(phase):
    if not phase["points"]:
        return "未记录"
    return f"{phase['mean']:.6g}（{phase['points']}点）"


def phase_change(before, after):
    if before["mean"] is None or after["mean"] is None:
        return "数据不足"
    if before["mean"] == 0:
        return "前段均值为零，无法计算比例"
    change = 100 * (after["mean"] - before["mean"]) / abs(before["mean"])
    direction = "下降" if change < 0 else "上升" if change > 0 else "持平"
    return f"{direction}{abs(change):.2f}%"


def generate(run, output, event_dir=None):
    config = json.loads((run / "config.json").read_text())
    old_summary = output / "summary.json"
    previous_trends = json.loads(old_summary.read_text()).get("trends", {}) if old_summary.is_file() else {}
    train = read_series(run / "log.jsonl") if (run / "log.jsonl").exists() else []
    validation_records = read_series(run / "validation.jsonl") if (run / "validation.jsonl").exists() else []
    candidates = ([Path(config["tensorboard_dir"]) / config["run_name"]]
                  if config.get("tensorboard_dir") else [])
    candidates.extend((run / "tensorboard", run.parent / "tensorboard" / run.name))
    events = event_dir if event_dir is not None else next(
        (path for path in candidates if path.is_dir() and list(path.glob("events.out.tfevents.*"))), candidates[0])
    trends = log_trends(train, validation_records)
    trends.update(event_trends(events))
    if "train/loss" not in trends:
        raise ValueError("No recorded training loss found in TensorBoard or log.jsonl")
    train = trends["train/loss"]["rows"]
    validation = trends.get("validation/loss", {"rows": []})["rows"]
    end = train[-1]["step"]
    checkpoint = run / "checkpoints" / f"checkpoint_{end:06d}.pt"
    summary = {
        "source_run": str(run.resolve()), "last_step": end,
        "checkpoint": str(checkpoint) if checkpoint.is_file() else None,
        "event_directory": str(events),
        "train": {str(width): compare_windows(train, end, width) for width in (5000, 3000)},
        "validation": {str(width): compare_windows(validation, end, width) for width in (5000, 3000)},
        "logged_mae": {},
    }
    for group in ("xyz", "quat", "gripper"):
        label = f"eef8_{group}_prediction_mae"
        rows = trends.get(f"validation/trajectory/{label}", {"rows": []})["rows"]
        if rows:
            summary["logged_mae"][group] = {
                "last_step": rows[-1]["step"], "last_value": rows[-1]["loss"],
                "units": "normalized_action_coordinates",
                **{str(width): compare_windows(rows, end, width) for width in (5000, 3000)},
            }
    summary["mae_history_available"] = {
        group: group in summary["logged_mae"] for group in ("xyz", "quat", "gripper")}
    mae_path = output / "mae.json"
    recalculated = json.loads(mae_path.read_text()) if mae_path.exists() else None
    if recalculated is not None:
        if any(Path(row["checkpoint"]).resolve().parent.parent != run.resolve()
               for row in recalculated["checkpoints"]):
            raise ValueError("mae.json contains checkpoints from a different training run")
        if (run / "validation_split.json").exists():
            split = json.loads((run / "validation_split.json").read_text())
            if recalculated["split_sha256"] != split["split_sha256"]:
                raise ValueError("mae.json uses a different fixed validation split")
    output.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "log.jsonl", "validation.jsonl", "validation_split.json", "result.json"):
        source = run / name
        if source.exists() and source.resolve() != (output / name).resolve():
            shutil.copyfile(source, output / name)
    if (run / "recipe").is_dir():
        shutil.copytree(run / "recipe", output / "recipe", dirs_exist_ok=True)
    summary["trends"] = {}
    used_paths = set()
    for tag, trend in sorted(trends.items()):
        path = trend_path(tag)
        if path in used_paths:
            raise ValueError(f"Multiple scalar tags map to {path}")
        used_paths.add(path)
        rows = trend["rows"]
        plot_trend(rows, output / path, tag, trend["source"], config["warmup_steps"])
        summary["trends"][tag] = {
            "source": trend["source"], "plot": path.as_posix(), "points": len(rows),
            "first_step": rows[0]["step"], "first_value": rows[0]["loss"],
            "last_step": rows[-1]["step"], "last_value": rows[-1]["loss"],
            **{str(width): compare_windows(rows, end, width) for width in (5000, 3000)},
        }
    if recalculated is not None:
        summary["checkpoint_mae"] = recalculated
    selected = report_tags(trends, validation_records)
    for _, tag in selected:
        if tag is not None:
            summary["trends"][tag]["phases"] = phase_means(trends[tag]["rows"], end)
    conclusions = []
    trend_table = ["| 指标（实际记录标签） | 来源 | 首次 → 最后 | 末5k前→后（点数）；下降 | 末3k前→后（点数）；下降 |",
                   "|---|---|---|---|---|"]
    for label, tag in selected:
        if tag is None:
            trend_table.append(f"| {label} | 未记录 | — | — | — |")
            conclusions.append(f"- `{label}`：未记录，无法分析。")
            continue
        item = summary["trends"][tag]
        phases = item["phases"]
        early, middle, late = phases[0], phases[(len(phases) - 1) // 2], phases[-1]
        phase_description = "；".join(
            f"{name}（{phase['start']}–{phase['end']}）{phase_text(phase)}"
            for name, phase in (("前期", early), ("中期", middle), ("末期", late)))
        conclusions.append(
            f"- [{tag}]({item['plot']})：{phase_description}。"
            f"前→中{phase_change(early, middle)}，中→末{phase_change(middle, late)}。")
        trend_table.append(f"| [{tag}]({item['plot']}) | {item['source']} | "
                           f"{item['first_value']:.6g} ({item['first_step']}) → "
                           f"{item['last_value']:.6g} ({item['last_step']}) | "
                           f"{window_text(item['5000'])} | {window_text(item['3000'])} |")
    phase_tables = []
    for name, prefix in (("训练", "train/"), ("验证", "validation/")):
        tags = [tag for _, tag in selected if tag is not None and tag.startswith(prefix)]
        if not tags:
            phase_tables.append(f"### {name}\n\n未记录 V/L/A loss。")
            continue
        headings = " | ".join(f"`{tag}`" for tag in tags)
        lines = [f"### {name}", "", f"| step 区间 | {headings} |",
                 "|---|" + "---|" * len(tags)]
        for index, phase in enumerate(summary["trends"][tags[0]]["phases"]):
            cells = " | ".join(phase_text(summary["trends"][tag]["phases"][index]) for tag in tags)
            lines.append(f"| {phase['start']}–{phase['end']} | {cells} |")
        phase_tables.append("\n".join(lines))
    report = f"""# {run.parent.name}：{end}步训练报告

## 全程趋势

{chr(10).join(conclusions)}

## 分阶段均值

以下为各阶段实际观测的原始均值和记录点数，不插值；各区间为左开右闭，
首区间包含 step 0。warmup 截止 step {config["warmup_steps"]}。

{chr(10).join(phase_tables)}

## 末段变化

{chr(10).join(trend_table)}

窗口以优化器 step 划分：末5k比较({end - 10000},{end - 5000}]与({end - 5000},{end}]；
末3k比较({end - 6000},{end - 3000}]与({end - 3000},{end}]。均使用原始观测；
下降=(前均值−后均值)/前均值，负值表示上升。验证点较少时不据此断言收敛。
各标签口径以原始记录为准，分领域 `loss_target` 不等同于全局 `loss`，
训练与验证的归约口径可能不同；未激活模态的零值不代表模型性能。

完整指标曲线仍在 `trends/`，每张包含全程及末10k；数据来源和统计见 `summary.json`。
原始配置见 [config.json](config.json)。
"""
    (output / "report.md").write_text(report)
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    current_paths = {item["plot"] for item in summary["trends"].values()}
    for item in previous_trends.values():
        old_path = item["plot"]
        candidate = output / old_path
        if (old_path not in current_paths and candidate.suffix == ".png"
                and candidate.resolve().is_relative_to((output / "trends").resolve()) and candidate.is_file()):
            candidate.unlink()
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--event-dir", type=Path, help="TensorBoard event directory for this run")
    args = parser.parse_args()
    summary = generate(args.run, args.output, event_dir=args.event_dir)
    print(json.dumps({"output": str(args.output), "validation": summary["validation"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
