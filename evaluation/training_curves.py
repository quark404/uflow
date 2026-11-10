"""Render immutable training snapshots and completed checkpoint VQA measurements."""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


LABELS = {"local4": "Local 4 GPU (batch 128)", "langfang": "Langfang 8 GPU (batch 256)",
          "aidc": "AIDC 8 GPU (batch 256)"}
COLORS = {"local4": "#4575b4", "langfang": "#e08214", "aidc": "#2b9d65"}


def records(path):
    with path.open() as source:
        return [json.loads(line) for line in source if line.strip()]


def metric(record, path):
    value = record
    for key in path.split("/"):
        value = value[key]
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"nonfinite metric: {path} at step {record['step']}")
    return value


def draw(axis, runs, path, title, *, validation=False, exposure=False):
    for label, run in runs.items():
        rows = run["validation" if validation else "train"]
        horizontal = np.array([row["step"] for row in rows])
        if exposure:
            horizontal = horizontal * run["observation"]["global_batch_size"] / 1e6
        vertical = np.array([metric(row, path) for row in rows])
        if validation:
            axis.plot(horizontal, vertical, ".-", color=COLORS[label], label=LABELS[label],
                      linewidth=1.5, markersize=3)
        else:
            axis.plot(horizontal, vertical, color=COLORS[label], alpha=.10, linewidth=.5)
            window = min(200, len(vertical))
            smoothed = np.convolve(vertical, np.ones(window) / window, mode="valid")
            axis.plot(horizontal[window - 1:], smoothed, color=COLORS[label],
                      label=LABELS[label], linewidth=1.4)
    axis.set(title=title, xlabel="Training sample exposures (million)" if exposure else "Optimizer step",
             ylabel="Flow loss")
    axis.grid(alpha=.22)


def finish(figure, destination, name):
    figure.tight_layout()
    figure.savefig(destination / f"{name}.png", dpi=160)
    figure.savefig(destination / f"{name}.svg")
    plt.close(figure)


def gpu_summary(path):
    utilization, power, memory = [], [], []
    uuids = set()
    with path.open() as source:
        reader = csv.DictReader(source, skipinitialspace=True)
        for row in reader:
            used = float(row["memory.used [MiB]"].split()[0])
            if used < 8192:
                continue
            uuids.add(row["uuid"])
            utilization.append(float(row["utilization.gpu [%]"].split()[0]))
            power.append(float(row["power.draw [W]"].split()[0]))
            memory.append(used)
    if not utilization:
        raise ValueError(f"no loaded-model GPU samples: {path}")
    return {"n_gpu_samples": len(utilization), "device_uuids": sorted(uuids),
            "utilization_mean_pct": float(np.mean(utilization)),
            "utilization_p10_pct": float(np.percentile(utilization, 10)),
            "utilization_p50_pct": float(np.median(utilization)),
            "below_50_pct_fraction": float(np.mean(np.array(utilization) < 50)),
            "power_mean_w": float(np.mean(power)), "max_memory_mib": max(memory)}


def build(snapshot, evaluation_root, report):
    destination = snapshot / "figures"
    destination.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    runs = {label: {"train": records(snapshot / label / "log.jsonl"),
                    "validation": records(snapshot / label / "validation.jsonl"),
                    "observation": json.loads((snapshot / label / "observation.json").read_text()),
                    "config": json.loads((snapshot / label / "config.json").read_text())}
            for label in LABELS}
    for run in runs.values():
        for kind in ("train", "validation"):
            steps = [row["step"] for row in run[kind]]
            if not steps or steps != sorted(set(steps)):
                raise ValueError(f"duplicate or unordered {kind} steps")
        if any(row["samples_seen"] != row["step"] * run["observation"]["global_batch_size"]
               for row in run["train"]):
            raise ValueError("sample exposure axis is not valid for this run")
    figure, axes = plt.subplots(2, 3, figsize=(16, 8))
    for axis, path, title in zip(axes[0], ("loss", "loss_vqa", "loss_trajectory"),
                                 ("Train: combined", "Train: VQA + caption", "Train: trajectory")):
        draw(axis, runs, path, title)
    for axis, path, title in zip(axes[1], ("loss", "domains/vqa/loss", "domains/trajectory/loss"),
                                 ("Held-out: combined", "Held-out: VQA + caption", "Held-out: trajectory")):
        draw(axis, runs, path, title, validation=True)
    axes[0, 0].legend(fontsize=8)
    figure.suptitle("V0 training and fixed held-out flow loss | raw + trailing 200-record mean")
    finish(figure, destination, "loss_overview")
    figure, axes = plt.subplots(2, 3, figsize=(16, 8))
    for axis, path, title, ceiling in zip(axes.flat,
            ("loss", "loss_vqa", "loss_trajectory", "loss_target_V", "loss_target_L", "loss_target_A"),
            ("Combined", "VQA + caption", "Trajectory", "Target V", "Target L", "Target A"),
            (2, 2, 3, 2, .8, 4)):
        draw(axis, runs, path, f"Train: {title}")
        axis.set_ylim(0, ceiling)
    axes[0, 0].legend(fontsize=8)
    figure.suptitle("Zoomed training losses | outliers outside display range retained in full-scale figures / CSV")
    finish(figure, destination, "loss_detail")
    figure, axes = plt.subplots(2, 3, figsize=(16, 8))
    for axis, modality in zip(axes[0], ("V", "L", "A")):
        draw(axis, runs, f"loss_target_{modality}", f"Train target {modality} (unweighted)")
    for axis, path, title in zip(axes[1], ("domains/vqa/loss_target_V",
                                         "domains/vqa/loss_target_L", "domains/trajectory/loss_target_A"),
                                 ("Held-out image/text V", "Held-out image/text L", "Held-out trajectory A")):
        draw(axis, runs, path, title, validation=True)
    axes[0, 0].legend(fontsize=8)
    finish(figure, destination, "modal_losses")
    tasks = {"vqa": ("vqa_answer", "caption_i2t", "caption_t2i", "caption_joint"),
             "trajectory": ("action_policy", "goal_prediction", "world_model", "joint_va",
                            "world_model_no_language")}
    figure, axes = plt.subplots(3, 3, figsize=(16, 11))
    for axis, (domain, task) in zip(axes.flat, ((domain, task) for domain, names in tasks.items() for task in names)):
        draw(axis, runs, f"domains/{domain}/loss_task_{task}", f"Held-out: {task}", validation=True)
    axes[0, 0].legend(fontsize=8)
    finish(figure, destination, "validation_tasks")
    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    for axis, path, title, validation in zip(axes.flat,
            ("loss", "loss", "domains/vqa/loss", "domains/trajectory/loss"),
            ("Train combined", "Held-out combined", "Held-out VQA + caption", "Held-out trajectory"),
            (False, True, True, True)):
        draw(axis, runs, path, title, validation=validation, exposure=True)
    axes[0, 0].legend(fontsize=8)
    finish(figure, destination, "sample_exposure")
    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    for axis, path, title, units in zip(axes.flat,
            ("last_step_seconds", "sec_per_step", "grad_norm", "lr"),
            ("Observed step time (raw + 200-record mean)", "Cumulative seconds/update (excluding validation)",
             "Gradient norm (raw + 200-record mean)", "Learning rate"),
            ("Seconds", "Seconds", "Norm", "LR")):
        draw(axis, runs, path, title)
        axis.set_ylabel(units)
    axes[0, 0].set_ylim(bottom=0, top=20)
    axes[0, 0].set_title("Observed step time (display 0-20s; full values in CSV)")
    axes[0, 1].set_ylim(bottom=0, top=10)
    axes[0, 0].legend(fontsize=8)
    finish(figure, destination, "performance")
    summary = []
    for label, run in runs.items():
        training, validation = run["train"], run["validation"]
        late = [row for row in training if 39000 < row["step"] <= 40000]
        summary.append({
            "run": label, "job_id": run["observation"]["job_id"], "step": training[-1]["step"],
            "batch": run["observation"]["global_batch_size"],
            "train_records": len(training), "validation_records": len(validation),
            "last_1000_train_loss": float(np.mean([row["loss"] for row in late])),
            "last_1000_step_seconds_mean": float(np.mean([row["last_step_seconds"] for row in late])),
            "last_1000_step_seconds_p50": float(np.median([row["last_step_seconds"] for row in late])),
            "last_1000_step_seconds_p95": float(np.percentile([row["last_step_seconds"] for row in late], 95)),
            "cumulative_seconds_per_step": training[-1]["sec_per_step"],
            "first_validation_loss": validation[0]["loss"], "last_validation_loss": validation[-1]["loss"],
            "last_validation_image_text_loss": validation[-1]["domains"]["vqa"]["loss"],
            "last_validation_trajectory_loss": validation[-1]["domains"]["trajectory"]["loss"],
            "last_validation_vqa_answer_loss": validation[-1]["domains"]["vqa"]["loss_task_vqa_answer"],
            "split_sha256": validation[-1]["split_sha256"],
        })
        summary[-1].update(gpu_summary(snapshot / label / "gpu.csv"))
        peak = max(training, key=lambda row: row["grad_norm"])
        summary[-1].update(peak_gradient_step=peak["step"], peak_gradient_norm=peak["grad_norm"],
                           loss_at_peak_gradient=peak["loss"])
    (snapshot / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (snapshot / "summary.csv").open("w") as output:
        writer = csv.DictWriter(output, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    for kind in ("train", "validation"):
        paths = (("loss", "loss_vqa", "loss_trajectory", "loss_target_V", "loss_target_L", "loss_target_A",
                  "last_step_seconds", "sec_per_step", "lr", "grad_norm")
                 if kind == "train" else
                 ("loss", "domains/vqa/loss", "domains/trajectory/loss",
                  "domains/vqa/loss_target_V", "domains/vqa/loss_target_L",
                  "domains/trajectory/loss_target_V", "domains/trajectory/loss_target_A",
                  *(f"domains/{domain}/loss_task_{task}" for domain, names in tasks.items() for task in names)))
        with (snapshot / f"{kind}_curves.csv").open("w") as output:
            writer = csv.writer(output)
            writer.writerow(["run", "step", "sample_exposures", *paths])
            for label, run in runs.items():
                for row in run[kind]:
                    writer.writerow([label, row["step"], row["step"] * run["observation"]["global_batch_size"],
                                     *(metric(row, path) for path in paths)])
    measurements = []
    baseline = None
    if evaluation_root and (evaluation_root / "trivial_baselines.json").is_file():
        baseline = json.loads((evaluation_root / "trivial_baselines.json").read_text())
    if evaluation_root and evaluation_root.exists():
        for marker in sorted(evaluation_root.glob("*/*/checkpoint_*/COMPLETED.json")):
            row = json.loads(marker.read_text())
            metadata = json.loads((marker.parent / "answers.json").read_text())["meta"]
            if row["n"] != 1000 or metadata["weight_variant"] != "model":
                raise ValueError("only completed fixed-n1000 raw model measurements belong in this report")
            measurements.append({"run": marker.parents[2].name, "steps": metadata["steps"],
                                 "probe_sha256": metadata["probe_sha256"], **row})
        if len({row["probe_sha256"] for row in measurements}) > 1:
            raise ValueError("mixed VQA probes")
        if baseline and any(row["probe_sha256"] != baseline["probe_sha256"] for row in measurements):
            raise ValueError("trivial baseline and checkpoints used different probes")
    if measurements:
        figure, axes = plt.subplots(1, 2, figsize=(12, 4))
        for label in ("langfang", "aidc"):
            for sampling_steps in (1, 16):
                selected = sorted((row for row in measurements if row["run"] == label
                                   and row["steps"] == sampling_steps), key=lambda row: row["step"])
                if not selected:
                    continue
                for axis, field in zip(axes, ("accuracy", "empty")):
                    vertical = [100 * row[field] / (row["n"] if field == "empty" else 1) for row in selected]
                    axis.plot([row["step"] for row in selected], vertical,
                              ".-" if sampling_steps == 16 else ".--", color=COLORS[label],
                              label=f"{label}, {sampling_steps} sampling steps")
        if baseline:
            baseline_percent = 100 * baseline["results"]["yes"]["accuracy"]
            axes[0].axhline(baseline_percent, color="gray", linestyle=":",
                            label=f"Always yes: {baseline_percent:.2f}%")
        for axis, title in zip(axes, ("VQAv2 n1000 soft accuracy", "Empty answer rate")):
            axis.set(title=title, xlabel="Checkpoint optimizer step", ylabel="Percent")
            axis.grid(alpha=.2)
            axis.legend(fontsize=8)
        finish(figure, destination, "vqav2_checkpoints")
    (snapshot / "vqav2_measurements.json").write_text(json.dumps(measurements, indent=2) + "\n")
    with (snapshot / "vqav2_curves.csv").open("w") as output:
        writer = csv.writer(output)
        writer.writerow(["run", "checkpoint_step", "sampling_steps", "n", "soft_accuracy_percent", "empty_percent"])
        writer.writerows([row["run"], row["step"], row["steps"], row["n"], 100 * row["accuracy"],
                          100 * row["empty"] / row["n"]] for row in measurements)
    relative = Path("../.output/training_reports") / snapshot.name
    lines = [
        "# V0 三组训练与 8 卡 checkpoint 评测",
        f"\n更新时间：{datetime.now(timezone.utc).isoformat()}。原始证据快照：`{snapshot}`。",
        "\n## 训练结果",
        "三组训练均到 40,000 optimizer steps；每 1k validation，每 5k 保存，共 8 个 checkpoint。",
        "本地 batch=128；两个 8 卡 batch=256（micro=4、accum=8）。同 step 不代表相同样本曝光或算力预算。",
        "三组均采用V0全量VQA+caption候选池与ABC-130K，5种轨迹任务；compile开启，峰值LR=4e-4，warmup=5k步。",
        "\n| 训练 | 最近1000步 train loss均值 | 1k→40k validation loss | 40k图文 / 轨迹 loss | 最近1000步秒/步均值 / P95 |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in summary:
        lines.append(f"| {LABELS[row['run']]} | {row['last_1000_train_loss']:.4f} | "
                     f"{row['first_validation_loss']:.4f} → {row['last_validation_loss']:.4f} | "
                     f"{row['last_validation_image_text_loss']:.4f} / {row['last_validation_trajectory_loss']:.4f} | "
                     f"{row['last_1000_step_seconds_mean']:.3f} / {row['last_1000_step_seconds_p95']:.3f} |")
    lines += [
        "\n两个8卡最终validation loss接近；本地batch只有一半，同40k步样本曝光为5.12M vs 10.24M，不能仅按终点loss判断硬件或实现优劣。",
        "40k附近validation仍有小幅波动，不用最后一个点单独宣称性能提升。后续生成正确率与loss分开评价。",
        "\n### 验证口径",
        "三组各有40个validation点，固定相同留出fingerprint："
        f"`{summary[0]['split_sha256']}`。每次1000条图文（600 VQA + 400 caption）和500条轨迹任务样本（100个episode×5任务）。",
        "训练前固定留出，并非每次validation重新抽样。来源内留出身份与训练采样分离；尚不等同于跨数据源图片全局去重。",
        "验证总loss按图文/轨迹各0.5聚合，不按1000:500样本数加权；模态权重V=1、L=0.25、A=1。"
        "任务表记录加权目标loss，模态图记录未乘模态权重的target均值，不应直接相加。",
        "\n### 数值波动",
        "下表是全40k步的梯度峰值；记录的是裁剪前norm，不代表裁剪失效。所有已绘制指标均为有限值。",
        "\n| 训练 | 峰值step | 裁剪前grad norm | 同步train loss |",
        "|---|---:|---:|---:|",
    ]
    for row in summary:
        lines.append(f"| {row['run']} | {row['peak_gradient_step']} | {row['peak_gradient_norm']:.2f} | "
                     f"{row['loss_at_peak_gradient']:.4f} |")
    lines += [
        "廊坊26864步出现明显孤立峰值；validation由26k的0.5156暂升至27k的0.5693，28k回到0.5132。"
        "这不是持续发散，但不能把该过程描述为完全无异常；现有日志不足以确定根因。",
        "\n### GPU监控",
        "按训练容器内全部GPU统计，过滤显存低于8GiB的准备期记录；保留验证、保存与等待期。均值为GPU×采样点算术平均，不是纯计算kernel占用率。",
        "\n| 训练 | GPU监控均值 | P10 / P50 | 利用率低于50%的采样占比 | GPU采样点数 |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in summary:
        lines.append(f"| {row['run']} | {row['utilization_mean_pct']:.2f}% | "
                     f"{row['utilization_p10_pct']:.1f}% / {row['utilization_p50_pct']:.1f}% | "
                     f"{100 * row['below_50_pct_fraction']:.2f}% | {row['n_gpu_samples']} |")
    lines += [
        "\n## 曲线",
        "下图直接从已保存JSONL标量重绘，不是TensorBoard网页截图；不依赖集群TensorBoard链接。",
        "训练曲线保留浅色原始值，实线是尾随200条记录均值；validation 保留全部原始点，不平滑。",
        "图文 domain 包含 VQA 和 caption，不能把其整体 loss 当作 VQAv2 正确率。V/L/A 为视觉/语言/动作 flow loss。",
    ]
    for name, title in (("loss_overview", "训练与验证总览"), ("loss_detail", "训练细节（限定纵轴，完整峰值见总览与模态图）"),
                        ("modal_losses", "模态loss"),
                        ("validation_tasks", "各任务验证loss"), ("sample_exposure", "按样本曝光对齐"),
                        ("performance", "训练耗时、梯度与学习率")):
        lines.append(f"\n### {title}\n![{title}]({relative}/figures/{name}.png)")
    lines += [
        "\n## VQAv2 checkpoint 评测",
        "两个8卡训练分别评测5k、10k、15k、20k、25k、30k、35k、40k；只使用raw `model`，不拼接EMA成绩。",
        "固定发布 `vqav2_n1000`；seed=0、batch=32、CFG=1、BF16+TF32；1步与16步采样分别报告，不混为一条曲线。",
        "该指标为VQA soft accuracy，不是机器人成功率。答案为空也计入分母；保留逐题答案和生成/解码诊断。",
        "同1000题的全答yes对照为23.77%；低于该对照的成绩不能包装成可用VQA能力。1步与16步差距也不能归因于是否写入EOS而不看诊断。",
        "沿用原有评测预处理/decoder，不为提高分数临时修改。训练池跨来源图片去重尚未全量审计，不声称已证明无污染泛化。",
        "\n| 训练 | checkpoint | 采样步数 | n | soft accuracy | 空答案 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(measurements, key=lambda row: (row["run"], row["step"], row["steps"])):
        lines.append(f"| {row['run']} | {row['step']} | {row['steps']} | {row['n']} | "
                     f"{100 * row['accuracy']:.2f}% | {row['empty']} |")
    if measurements:
        lines.append(f"\n![VQAv2 checkpoint曲线]({relative}/figures/vqav2_checkpoints.png)")
        lines += ["\n### 评测解读",
                  "这是固定1000题、单个噪声seed的描述性曲线，没有多seed误差条；不把小幅分差当显著提升。"]
        for label in ("langfang", "aidc"):
            for sampling_steps in (1, 16):
                selected = [row for row in measurements if row["run"] == label and row["steps"] == sampling_steps]
                if len(selected) != 8:
                    continue
                best = max(selected, key=lambda row: row["accuracy"])
                last = max(selected, key=lambda row: row["step"])
                lines.append(f"- {label}，{sampling_steps}步采样：40k为{100 * last['accuracy']:.2f}%，"
                             f"曲线内最高为{100 * best['accuracy']:.2f}%（{best['step']}步checkpoint）；"
                             f"40k空答案{last['empty']}/1000，非有限状态{last['nonfinite_states']}。"
                             "最高点只是同一probe的事后观察，不是独立模型选择测试。")
        controls = list(evaluation_root.glob("*/sampling_1/head_controls.json"))
        if controls:
            control = json.loads(controls[0].read_text())["results"]
            lines.append("- 额外GT文本重建对照（已提供真实答案，绝非VQA分数）："
                         f"独立答案编码→解码精确重建{100 * control['training_answer_states']['exact_reconstruction']:.1f}%，"
                         f"参考caption编码→解码为{100 * control['reference_caption_states']['exact_reconstruction']:.1f}%。"
                         "存在编码/解码兼容性差异；但该对照不等于已定位全部生成性能问题。")
    lines.append(f"\n已完成 {len(measurements)}/32 个checkpoint×采样步数评测；未完成的组合不补零。")
    lines += ["\n## 证据与口径",
              f"- 每组原始 `log.jsonl`、`validation.jsonl`、`config.json`、`gpu.csv`、holdout及SHA256：`{snapshot}`。",
              f"- 逐checkpoint原始评测、权重文件SHA256与容器/冻结代码身份：`{evaluation_root}`；同名checkpoint按训练任务分别存放。",
              "- `train_curves.csv`、`validation_curves.csv`、`summary.csv`可导入表格软件复画；缺失评测不记成0。",
              "- validation 为训练前固定留出的loss验证；图中VQA性能来自独立固定1000题生成评测，两者不可互换。",
              "- `last_step_seconds`为各rank单步时间最大值；`sec_per_step`是累计均值且扣除validation，不等于纯GPU计算时间。",
              "- 性能图步时显示范围0–20秒、累计均值0–10秒，超范围数据仍保留在原始JSONL；不据此声称没有长尾。",
              "- 各图同时保存PNG（汇报插图）和SVG（矢量）；未改动训练配置或运行中的程序。"]
    report.write_text("\n".join(lines) + "\n")
    print(json.dumps({"report": str(report), "figures": str(destination),
                      "vqav2_completed": len(measurements), "summary": summary}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--evaluation-root", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    build(args.snapshot, args.evaluation_root, args.report)


if __name__ == "__main__":
    main()
