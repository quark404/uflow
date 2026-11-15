"""Create a compact, self-contained report from one training run's original logs."""

import argparse
from collections import deque
import json
import math
from pathlib import Path
import shutil
from statistics import mean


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


def plot_trend(train, validation, path, warmup=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(12, 7))
    end = train[-1]["step"]
    for column, rows, title in ((0, train, "Train: trailing 1k-step mean"),
                               (1, validation, "Fixed validation: trailing 3-check mean")):
        if not rows:
            continue
        steps = [row["step"] for row in rows]
        smoothed = trailing_mean(rows, steps=1000) if column == 0 else trailing_mean(rows, points=3)
        for line, axis in enumerate(axes[:, column]):
            if column == 1:
                axis.plot(steps, [row["loss"] for row in rows], ".-", color="gray", alpha=0.5,
                          linewidth=0.7, label="recorded validation")
            axis.plot(steps, smoothed, color="#1768ac", linewidth=1.6, label="trailing mean")
            axis.set(xlabel="Optimizer step", ylabel="Loss (configured objective)",
                     title=f"{title} — {'full run' if line == 0 else 'last 10k steps'}")
            if line == 0:
                axis.set_yscale("log")
                if 0 < warmup < end:
                    axis.axvline(warmup, color="#bd7400", linestyle=":", label="warmup ends")
            else:
                axis.set_xlim(max(0, end - 10000), end)
                tail = [value for step, value in zip(steps, smoothed) if step >= end - 10000]
                if column == 1:
                    tail += [row["loss"] for row in rows if row["step"] >= end - 10000]
                if tail:
                    margin = max((max(tail) - min(tail)) * 0.15, max(tail) * 0.02)
                    axis.set_ylim(max(0, min(tail) - margin), max(tail) + margin)
            axis.grid(alpha=0.2)
            axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def generate(run, output):
    config = json.loads((run / "config.json").read_text())
    train = read_series(run / "log.jsonl")
    validation = read_series(run / "validation.jsonl") if (run / "validation.jsonl").exists() else []
    end = train[-1]["step"]
    checkpoint = run / "checkpoints" / f"checkpoint_{end:06d}.pt"
    intervals = {after["step"] - before["step"] for before, after in zip(train, train[1:])}
    cadence = f"{next(iter(intervals))}步" if len(intervals) == 1 else "不足两点或不等间隔"
    summary = {
        "source_run": str(run.resolve()), "last_step": end,
        "checkpoint": str(checkpoint) if checkpoint.is_file() else None,
        "train": {str(width): compare_windows(train, end, width) for width in (5000, 3000)},
        "validation": {str(width): compare_windows(validation, end, width) for width in (5000, 3000)},
        "logged_mae": {},
    }
    for group in ("xyz", "quat", "gripper"):
        label = f"eef8_{group}_prediction_mae"
        rows = [{"step": row["step"], "loss": row["domains"]["trajectory"][label]}
                for row in validation if label in row.get("domains", {}).get("trajectory", {})]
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
    plot_trend(train, validation, output / "trend.png", config["warmup_steps"])
    table = ["| 指标 | 前窗口均值 | 后窗口均值 | 下降 | 观测点数 |",
             "|---|---:|---:|---:|---:|"]
    for domain, label in (("train", "train"), ("validation", "固定验证")):
        for width in (5000, 3000):
            row = summary[domain][str(width)]
            if row is not None:
                table.append(f"| {label}：末{width // 1000}k vs 前{width // 1000}k | "
                             f"{row['before_mean']:.6f} | {row['after_mean']:.6f} | "
                             f"{row['drop_percent']:.2f}% | {row['before_points']}/{row['after_points']} |")
    recent = summary["validation"]["3000"]
    if recent is None:
        conclusion = "末段固定验证不足两个3k窗口，不能判断泛化指标是否继续下降。"
    elif recent["drop_percent"] <= 0:
        conclusion = f"末3k固定验证没有继续下降（下降幅度{recent['drop_percent']:.2f}%），已基本平台；不能仅凭train下降宣称继续改善。"
    else:
        conclusion = f"末3k固定验证仍下降{recent['drop_percent']:.2f}%，但应与前一阶段收益比较，不等于闭环成功率提高。"
    if summary["logged_mae"]:
        mae_table = ["| 指标（归一化坐标） | 最近step | 最近MAE | 末5k下降 | 末3k下降 |",
                     "|---|---:|---:|---:|---:|"]
        for group, label in (("xyz", "XYZ"), ("quat", "四元数分量"), ("gripper", "夹爪")):
            row = summary["logged_mae"].get(group)
            if row is not None:
                drops = [f"{row[str(width)]['drop_percent']:.2f}%"
                         if row[str(width)] is not None and row[str(width)]["drop_percent"] is not None
                         else "未记录足够观测" for width in (5000, 3000)]
                mae_table.append(f"| {label} | {row['last_step']} | {row['last_value']:.6f} | {' | '.join(drops)} |")
        mae_text = "\n".join(mae_table) + "\n\n日志MAE为实际clean预测绝对误差，单位为归一化坐标；未经来源scale换算，不标成mm或原生夹爪值。"
    else:
        mae_text = "历史日志未记录XYZ/四元数MAE，不能从flow MSE还原。"
    if recalculated is not None:
        summary["checkpoint_mae"] = recalculated
        mae_table = ["| checkpoint | XYZ MAE（mm） | 四元数分量 MAE | 夹爪 MAE（原生） |",
                     "|---|---:|---:|---:|"]
        for row in recalculated["checkpoints"]:
            mae_table.append(f"| {row['step']} | {row['xyz_mae_mm']:.4f} | "
                             f"{row['quat_component_mae']:.6f} | {row['gripper_mae_native']:.6f} |")
        mae_text += "\n\n" + "\n".join(mae_table) + "\n\n现有checkpoint重新计算，非历史逐1k观测。"
        mae_text += "同100条固定验证窗口、原2-rank划分和种子；单次加噪输入的clean预测，非20轮闭环。"
        mae_text += "四元数是未经预测单位化/符号对齐的qwxyz分量MAE，与训练标签口径一致，非角误差。"
    report = f"""# {run.parent.name}：{end}步训练报告

## 结论

{conclusion}

## 最后几k步是否还在下降

{chr(10).join(table)}

窗口均为左开右闭，以optimizer step划分；负下降表示变差。
末5k比较({end - 10000},{end - 5000}]与({end - 5000},{end}]；
末3k比较({end - 6000},{end - 3000}]与({end - 3000},{end}]。统计使用原始记录，不用平滑值。

![全程与末段平滑趋势](trend.png)

训练为1000step尾随均值（本run记录间隔：{cadence}），验证为3次检查尾随均值；
warmup终点以虚线标注，原始验证点保留，未插值。末3k验证观测稀疏，不据此宣称统计显著差异。

## 动作MAE

{mae_text}

## 配置与来源

完整配置见[config.json](config.json)，实际存在的原始log.jsonl / validation.jsonl与result.json各保留一份，不导出CSV。
action_dim={config['action_dim']}，state_dim={config['state_dim']}，horizon={config['action_horizon']}；
micro={config['micro_batch_size']} / accum={config['grad_accum_steps']}，batch={config['batch_size']}，
warmup={config['warmup_steps']}，LR={config['learning_rate']}，训练seed={config['seed']}。
原始run：`{run.resolve()}`。固定验证loss、动作MAE与仿真成功率分别解释。
"""
    (output / "report.md").write_text(report)
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = generate(args.run, args.output)
    print(json.dumps({"output": str(args.output), "validation": summary["validation"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
