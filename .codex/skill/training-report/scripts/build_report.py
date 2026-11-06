"""Generate a cluster-only JUICE training report from explicitly supplied evidence."""

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / f"training-report-{os.getuid()}"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import yaml

from summarize_logs import load_records, summarize


METRICS = ("loss", "loss_V", "loss_L", "loss_A", "loss_A_native", "loss_A_padding", "grad_norm")
LABELS = ("总loss", "V：视觉", "L：语言", "A：动作，含padding", "真实动作维度", "padding维度", "裁剪前梯度范数")


def mean(records, metric):
    return statistics.mean(record[metric] for record in records)


def analyze_cluster(records, config, observation, window):
    if window < 1 or len(records) < 2 * window:
        raise ValueError("Need two full disjoint logged-observation windows")
    for record in records:
        if any(not isinstance(record.get(metric), (int, float))
               or not math.isfinite(record[metric]) for metric in METRICS):
            raise ValueError("Required loss/gradient metrics must be present and finite")
        expected = sum(config[weight] * record[metric] for weight, metric in
                       (("lambda_img", "loss_V"), ("lambda_txt", "loss_L"), ("lambda_action", "loss_A")))
        if abs(record["loss"] - expected) > 2e-6:
            raise ValueError("Logged modality loss identity does not match configured weights")
    ready = next((event for event in observation.get("events", []) if event["event"] == "training_ready"), None)
    if not ready or ready["world_size"] < 2 or ready["global_batch_size"] != config["batch_size"]:
        raise ValueError("Cluster training-ready evidence must match the configured batch")
    if observation.get("last_step_in_snapshot") != records[-1]["step"]:
        raise ValueError("Status snapshot and metric tail disagree; do not merge inconsistent observations")
    result = summarize(records, METRICS, window, config["warmup_steps"])
    result.update(run_scope="cluster_only", observed_at=observation["checked_at"],
                  job_id=observation["job_id"], status=observation["status"], training_ready=ready)
    finished = observation.get("training_result") or next(
        (event for event in observation.get("events", []) if event.get("event") == "training_finished"), None)
    result["completed_budget"] = False
    if finished is not None:
        if (finished.get("step") != records[-1]["step"] or not isinstance(finished.get("reason"), str)
                or not isinstance(finished.get("elapsed_seconds"), (int, float))
                or not math.isfinite(finished["elapsed_seconds"]) or finished["elapsed_seconds"] <= 0):
            raise ValueError("Terminal training result must match the metric tail and have finite elapsed time")
        result["training_result"] = finished
        result["completed_budget"] = (observation["status"] == "Succeeded"
                                      and finished["reason"] == "num_steps"
                                      and finished["step"] == config.get("num_steps"))
        initialized = ready.get("initialization_seconds")
        if isinstance(initialized, (int, float)) and math.isfinite(initialized):
            if finished["elapsed_seconds"] <= initialized:
                raise ValueError("Terminal elapsed time must exceed training initialization")
            result["training_loop_seconds_per_step"] = (
                finished["elapsed_seconds"] - initialized) / finished["step"]
    if all(isinstance(record.get("elapsed_seconds"), (int, float))
           and math.isfinite(record["elapsed_seconds"]) for record in records):
        monotonic = all(current["elapsed_seconds"] >= previous["elapsed_seconds"]
                        for previous, current in zip(records, records[1:]))
        selected = records[-min(21, len(records)):]
        elapsed = selected[-1]["elapsed_seconds"] - selected[0]["elapsed_seconds"]
        if monotonic and elapsed > 0:
            result["recent_elapsed_seconds_per_step"] = elapsed / (selected[-1]["step"] - selected[0]["step"])
    return result


def terminal_summary(observation, result):
    finished = result.get("training_result")
    if finished is None:
        return "尚未取得与指标末尾匹配的训练终止事件。"
    parts = [f"最终停止原因为`{finished['reason']}`，终止步数{finished['step']:,}。"]
    if observation.get("finished_at_utc"):
        finish = datetime.fromisoformat(observation["finished_at_utc"])
        local = finish.astimezone(timezone(timedelta(hours=8)))
        parts.append(f"平台结束时间为北京时间{local:%Y-%m-%d %H:%M:%S}"
                     f"（UTC {finish.astimezone(timezone.utc):%Y-%m-%d %H:%M:%S}）。")
    platform_seconds = observation.get("platform_runtime_seconds")
    if isinstance(platform_seconds, (int, float)) and math.isfinite(platform_seconds):
        parts.append(f"平台运行时长{platform_seconds / 3600:.2f}小时，不含排队。")
    parts.append(f"训练入口至结束{finished['elapsed_seconds'] / 3600:.2f}小时，包含数据准备、初始化与保存。")
    if result.get("training_loop_seconds_per_step"):
        parts.append(f"从training_ready至training_finished平均"
                     f"{result['training_loop_seconds_per_step']:.2f}秒/步，包含保存和停顿。")
    parts.append("任务已结束，不再估算剩余训练时间。")
    return " ".join(parts)


def plot_losses(records, output, window):
    figure, panels = plt.subplots(2, 2, figsize=(14, 9))
    for panel, metric, title, color in zip(
            panels.flat, ("loss", "loss_V", "loss_L", "loss_A"),
            ("Total", "Vision V", "Language L (before modality weight)", "Action A (includes padding)"),
            ("#2563eb", "#7c3aed", "#b45309", "#be185d")):
        steps = [record["step"] for record in records]
        values = [record[metric] for record in records]
        smooth = [statistics.mean(values[max(0, index - window + 1):index + 1]) for index in range(len(values))]
        panel.plot(steps, values, color=color, alpha=0.25, linewidth=0.9, label="Recorded loss")
        panel.plot(steps, smooth, color=color, linewidth=2, label=f"Trailing mean: {window} logged points")
        panel.set(title=title, xlabel="Optimizer step", ylabel=metric)
        panel.set_yscale("linear")
        panel.set_ylim(bottom=0)
        panel.set_xlim(0, steps[-1] * 1.01)
        panel.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        panel.grid(alpha=0.18)
        panel.legend(frameon=False, fontsize=9)
    figure.suptitle("JUICE | Cluster training loss", fontsize=18, y=0.98)
    figure.text(0.5, 0.025, "Linear axes. Logged observations are not averages of the intervals between them.\n"
                "V/L/A include domain shares but not modality weights; action loss includes padding.",
                ha="center", fontsize=10)
    figure.tight_layout(rect=(0.015, 0.075, 0.99, 0.94))
    figure.savefig(output, dpi=170)
    plt.close(figure)


def report_catalog(registry):
    version = registry.get("version", 1)
    if version not in (1, 2):
        raise ValueError("Unsupported dataset registry version")
    if version == 1:
        return registry["datasets"]
    sources = {}
    for dataset in registry["datasets"].values():
        if "reader" not in dataset:
            continue
        for partition in dataset["partitions"].values():
            for location, name in partition["names"].items():
                root = Path(dataset["locations"][location]).expanduser()
                if not root.is_absolute():
                    raise ValueError("Dataset location must be absolute")
                directory = Path(os.path.abspath(root / partition.get("path", ".")))
                if not directory.is_relative_to(root) or name in sources:
                    raise ValueError("Dataset partition escapes its root or repeats a source name")
                sources[name] = {**dataset["reader"], **partition.get("reader", {}), "root": str(directory)}
    return sources


def describe_data(config, source_root, data_observation=None):
    catalog_path = source_root / config["dataset_info_path"]
    catalog = report_catalog(json.loads(catalog_path.read_text()))
    task_path = source_root / config["trajectory_config"]
    tasks = yaml.safe_load(task_path.read_text())
    episode_path = (task_path.parent / tasks["episode_config"]).resolve()
    episode = yaml.safe_load(episode_path.read_text())
    names = config["train_datasets"]
    weights = config.get("vqa_source_weights") or [1.0] * len(names)
    if len(weights) != len(names) or sum(weights) <= 0:
        raise ValueError("VQA source weights do not match configured datasets")
    observed = {item["dataset"]: item for item in (data_observation or {}).get("vqa_sources", [])}
    if observed and set(observed) != set(names):
        raise ValueError("Data observation sources do not match the run configuration")
    paths = [Path(catalog[name]["root"]) / catalog[name]["split"] for name in names]
    prefix = os.path.commonpath([str(path) for path in paths])
    rows = []
    for name, weight, path in zip(names, weights, paths):
        item = observed.get(name, {})
        count = f"{item['selected']:,}" if "selected" in item else "未获取"
        questions = f"{item['source_questions']:,}" if "source_questions" in item else "未获取"
        source = catalog[name].get("source", name)
        rows.append(f"| {source} | `{path.relative_to(prefix)}` | {questions} | {count} | {weight/sum(weights)*100:.0f}% |")
    summary = (data_observation or {}).get("trajectory_summary") or {}
    episodes = f"{summary['episodes']:,}" if "episodes" in summary else "未获取"
    candidates = f"{summary['candidate_tasks']:,}" if "candidate_tasks" in summary else "未获取"
    total = sum(item["selected"] for item in observed.values()) if observed else None
    counts_text = (f"集群启动时{len(names)}源筛选后合计**{total:,}条问答**，各源`complete_scan=true`。"
                   if observed and all(item.get("complete_scan") for item in observed.values())
                   else "完整的集群启动时VQA数量/扫描完成证据尚未获取。")
    checked_text = (f"启动统计补充采集时间为UTC {data_observation['checked_at']}；这是历史准备日志，不是重新扫描数据。"
                    if data_observation else "以下未获取的实测数量不从其他运行补填。")
    runtime_ref = "E8、" if data_observation else ""
    source_balance = "等权" if all(weight == weights[0] for weight in weights) else "配置权重"
    exposures = config["num_steps"] * config["batch_size"]
    section = f"""### 2.1 使用数据说明

**本训练不是使用bucket里的所有数据，而是冻结配置指定的{len(names)}源VQA train和ABC train。**数据从`/horizon-bucket/robot_lab`、`/horizon-bucket/robot_lab2`读取，不使用`/jfs-public`路径，不迁移或重命名数据。[E1、E9、E10、E11]

#### VQA：单图＋问题 → 答案

训练目录的公共前缀为`{prefix}`；下表目录为相对此前缀的路径。原始问题数来自源统计，筛选后数量来自集群启动日志，采样占比是VQA域内部的配置概率，不是按数据集大小分配。[{runtime_ref}E9]

| 数据源 | train目录 | 原始问题数 | 筛选后问答数 | VQA域内名义概率 |
|---|---|---:|---:|---:|
{chr(10).join(rows)}

{counts_text} 该完成标记表示索引/标签候选扫描完成，不代表逐张图像完成解码验证。`train_dataset_samples`中的0表示不设置候选条数上限，**不是跳过数据**。

筛选要求包括非空有效问答、同一image/episode内重复问答去重、英文问题及英文/数字答案、tokenizer无unknown token、文本canvas不超过{config['text_canvas']}、答案窗口不超过{config['qa_answer_window']}。有效候选全量建池，图像按采样需要读取并缩放到{config['image_size']}×{config['image_size']}。[E5、E12]

#### ABC轨迹：当前图像＋指令 → 动作/未来视觉

- 轨迹数据：`{episode['splits']['train']}`；仅使用train，配置中登记的val没有加入本次训练。
- 目录索引：`{episode['catalog']}`。
- 英文WAM标注：`{episode['annotations']['root']}`；标注出错按配置skip。
- 摄像头：`{tasks['cameras']}`；图像{tasks['image_size']}×{tasks['image_size']}；动作预测{config['action_horizon']}步，使用`{config['action_normalization']}`，padding至{config['action_dim']}维。
- 集群启动时实测**{episodes}条episode**，没有`max_episodes`上限。生成的候选任务窗口合计{candidates}，**窗口数不是轨迹条数或已训练样本数**。[{runtime_ref}E10、E11]

| 轨迹任务 | 目标 | 取样约束 |
|---|---|---|
| action_policy | 未来{config['action_horizon']}步动作A | anchor stride1，尾部不足{config['action_horizon']}步丢弃 |
| goal_prediction | episode末尾目标图像V | 不要求success=true |
| world_model | 给定未来动作条件，预测对应未来图像V | {config['action_horizon']}步动作作为条件，尾部不足丢弃 |
| joint_va | 联合预测未来图像V及{config['action_horizon']}步动作A | anchor stride1，尾部不足{config['action_horizon']}步丢弃 |

四类任务配置权重均为1，通过任务分区加权抽样；不是按候选窗口数直接决定任务比例。它们不生成语言计划，英文指令作为条件。[E1、E10、E13、E14]

#### 混合、重复采样与全量的含义

配置`mixed_domain_cycle=[vqa, trajectory]`，每个完整累积窗口内VQA/trajectory各50%；global batch{config['batch_size']}对应各{config['batch_size']//2}条样本曝光。VQA先按{source_balance}选源，再在对应rank/worker候选分片内有放回随机取问答；本次等权配置下，**小数据源会比大数据源被重复得更频繁**。[E5、E13]

若完成{config['num_steps']:,}步，总样本曝光为**{exposures:,}次**，其中VQA和轨迹各{exposures//2:,}次。曝光允许重复，不等于不同样本数，也不保证遍历全部候选；“全量”指配置指定的{len(names)}源问答及全部train轨迹参与候选构建且无debug限额。轨迹任务窗口在内存重建，媒体按需解码，不表示所有帧已完整验证。[{runtime_ref}E13、E14]

{checked_text}
"""
    paths = [catalog_path, task_path, episode_path,
             source_root / "juice/data/adapters/lmdb_vqa.py",
             source_root / "juice/train/trajectory_data.py",
             source_root / "juice/data/trajectories/dataset.py"]
    return section, paths


def build_report(args):
    output = args.output_dir.resolve()
    if (output / "REPORT.md").exists() and not args.replace:
        raise FileExistsError("Report exists; use --replace for an explicitly authorized report revision")
    records, source = load_records(args.metrics)
    config = yaml.safe_load(args.config.read_text())
    observation = json.loads(args.observation.read_text())
    data_observation = json.loads(args.data_observation.read_text()) if args.data_observation else None
    if data_observation and data_observation["job_id"] != observation["job_id"]:
        raise ValueError("Data preparation evidence belongs to a different job")
    data_section, data_paths = describe_data(config, args.source_root, data_observation)
    result = analyze_cluster(records, config, observation, args.window)
    if result["completed_budget"]:
        data_section = data_section.replace(f"若完成{config['num_steps']:,}步", f"本次已完成{config['num_steps']:,}步")
    for input_path in (args.metrics, args.config, args.observation):
        if input_path.resolve() in {output / name for name in
                                    ("REPORT.md", "report-statistics.json", "evidence-index.json", "cluster-loss.png")}:
            raise ValueError("An output would overwrite an input")
    output.mkdir(parents=True, exist_ok=True)
    cutoff = datetime.fromisoformat(observation["checked_at"]).astimezone(timezone(timedelta(hours=8)))
    early, late = records[:args.window], records[-args.window:]
    post = [record for record in records if record["step"] > config["warmup_steps"]][:args.window]
    latest = records[-1]
    checkpoints = [event for event in observation["events"] if event["event"] == "checkpoint_saved"]
    checkpoint_text = (f"最新保存记录为step{checkpoints[-1]['step']:,}，耗时{checkpoints[-1]['seconds']:.2f}秒。"
                       if checkpoints else "提供材料中没有checkpoint保存成功记录。")
    if checkpoints and checkpoints[-1].get("path"):
        checkpoint_text += f" 保存时记录路径为`{checkpoints[-1]['path']}`；该记录不证明任务结束后文件仍可访问。"
    ready = result["training_ready"]
    ranks, batch = ready["world_size"], config["batch_size"]
    parameter_count = ready.get("parameters")
    parameter_text = f"{parameter_count:,}" if isinstance(parameter_count, int) else "未记录"
    seconds_per_step = result.get("recent_elapsed_seconds_per_step")
    throughput = batch / seconds_per_step if seconds_per_step else None
    eta_text = "提供材料不足以稳定估算剩余时间。"
    if result.get("training_result"):
        eta_text = terminal_summary(observation, result)
    elif seconds_per_step and observation["status"] == "Running":
        hours = max(0, config["num_steps"] - latest["step"]) * seconds_per_step / 3600
        eta = cutoff + timedelta(hours=hours)
        eta_text = (f"由最近至多2,000步的elapsed差估算，含保存/停顿约{seconds_per_step:.2f}秒/步，"
                    f"样本曝光吞吐约{throughput:.2f}/秒；若速度保持，剩余约{hours:.1f}小时，"
                    f"条件性预计北京时间{eta:%m月%d日 %H:%M}完成。该估算不包含已发生的排队时间，也不是完成承诺。")
    rows = []
    for metric, label in zip(METRICS, LABELS):
        first, last = mean(early, metric), mean(late, metric)
        change = f"{100 * (1 - last / first):.1f}%" if first > 0 else "不适用"
        rows.append(f"| {label} | {first:.6f} | {last:.6f} | {change} |")
    post_text = "排除warmup后的样本点不足，未生成该对照。"
    if len(post) == args.window and post[-1]["step"] < late[0]["step"]:
        reductions = [100 * (1 - mean(late, metric) / mean(post, metric)) for metric in ("loss_V", "loss_L", "loss_A")]
        post_text = (f"为降低初始瞬态影响，改用step{post[0]['step']}–{post[-1]['step']}的{args.window}点"
                     f"作为早期窗口，V/L/A相对末期仍分别下降{reductions[0]:.1f}%、{reductions[1]:.1f}%、{reductions[2]:.1f}%。")
    metrics_finite = len(result["nonfinite_metrics"]) == 0
    progress_label = "已完成" if result["completed_budget"] else "已记录至"
    next_checkpoint_step = ("确认最终产物可访问并补充checkpoint回读验证；训练已结束，无需继续等待。"
                            if result.get("training_result") else
                            "按既定预算观察终止原因和最终保存，补充checkpoint回读验证。")
    error_count = len(observation.get("error_lines", []))
    full_data = config.get("train_dataset_samples") == [0] * len(config.get("train_datasets", []))
    sources = [
        ("E1", "集群冻结训练配置", args.config, "模型、数据限额、batch、LR及预算"),
        ("E2", "集群指标快照", args.metrics, f"step{records[0]['step']}–{latest['step']}；{len(records)}个记录点"),
        ("E3", "状态及事件快照", args.observation, f"UTC {observation['checked_at']}；就绪、保存与异常检查"),
    ]
    for identity, relative, label in (
            ("E4", "juice/train/vla.py", "V/L/A目标、掩码与损失"),
            ("E5", "juice/train/mixed_data.py", "域混合与窗口归一化"),
            ("E6", "juice/train/trainer.py", "训练循环、记录和保存方式"),
            ("E7", "juice/representations.py", "视觉与文本表示")):
        path = args.source_root / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        sources.append((identity, label, path, relative))
    if args.data_observation:
        sources.append(("E8", "集群启动数据准备统计", args.data_observation, "来源数量、完整扫描标记及轨迹任务池"))
    for identity, path, label in zip(
            ("E9", "E10", "E11", "E12", "E13", "E14"), data_paths,
            ("冻结数据目录", "轨迹任务规则", "ABC数据及标注来源", "VQA筛选实现", "轨迹抽样实现", "轨迹窗口生成实现")):
        sources.append((identity, label, path, "冻结源码/配置"))
    evidence = {"run_scope": "cluster_only", "observed_at": observation["checked_at"], "sources": []}
    evidence_rows = []
    for identity, label, path, locator in sources:
        relative = os.path.relpath(path.resolve(), output)
        evidence["sources"].append({"id": identity, "path": str(path.resolve()),
                                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "locator": locator})
        evidence_rows.append(f"| {identity} | [{label}]({relative}) | {locator} |")
    result.update(source=source, run_scope="cluster_only", generated_at=datetime.now(timezone.utc).isoformat())
    report = f"""# JUICE {ranks}卡集群训练技术报告

> 观测截止：**{cutoff:%Y年%m月%d日 %H:%M:%S}，北京时间（UTC+8）**。任务状态：{observation['status']}。本报告只分析该集群，不包含其他运行的损失、基准或能力结论。

任务：`{observation['job_id']}`；队列：`{observation['queue']}`。[E3]

## 1. 结论

- {progress_label}**{latest['step']:,}/{config['num_steps']:,}步（{latest['step']/config['num_steps']*100:.2f}%）**，最新总loss为{latest['loss']:.6f}。[E2]
- 已记录数值均有限：**{'是' if metrics_finite else '否'}**。本次检索日志匹配到{error_count}条运行错误；该检查不代表对全部节点系统日志的完整审计。[E2、E3]
- 总loss早晚窗口均值为{mean(early,'loss'):.6f}→{mean(late,'loss'):.6f}。这描述训练趋势，**不能单独证明充分收敛、有效利用条件信息或真实任务能力**。
- 当前提供材料**没有该集群checkpoint的简单去噪基准、固定验证集、VQA正确率或机器人闭环成功率**，能力结论保持未验证，不引用其他运行的评测结果。

## 2. 配置与实际执行

| 项目（配置与就绪事件） | 取值 |
|---|---|
| 参数量、训练rank、global batch | {parameter_text}参数；{ranks} rank；batch{batch} |
| 模型结构 | hidden{config['hidden_size']}、depth{config['depth']}、{config['num_heads']} heads、head_dim{config['head_dim']} |
| 初始化 | {'从零初始化' if config.get('init_from') is None else '配置有初始化权重，需结合运行事件确认'} |
| 数据配置 | {len(config.get('train_datasets',[]))}源VQA；样本限额为{config.get('train_dataset_samples')}，{'表示不限额' if full_data else '存在限额'}；轨迹配置`{config.get('trajectory_config')}` |
| 数据准备 | 配置{config['data_preparation_ranks']} rank×{config['data_preparation_threads']} I/O |
| batch构成 | {ranks}×micro{config['micro_batch_size']}×累积{config['grad_accum_steps']}＝{batch} |
| 训练预算 | {config['num_steps']:,}更新步；log{config['log_every']}；checkpoint{config['ckpt_every']}，keep{config['save_keep']} |
| 模态权重 | V={config['lambda_img']}，L={config['lambda_txt']}，A={config['lambda_action']} |
| 动作设置 | {config['action_horizon']}步、{config['action_dim']}维，`{config['action_mode']}`，`{config['action_normalization']}` |

配置来源E1，就绪事件E3确认实际rank、参数量和global batch。数据配置不限额不等于已验证全部媒体或完整遍历；数据路径、采样口径及启动时实测数量见下节。

冻结代码采用AdamW，LR前{config['warmup_steps']}更新步从1e-6线性升至{config['learning_rate']:g}后保持，不是cosine衰减；动作padding维度参与loss。产物目录按配置为`{config['output_dir']}/<run_name>`，不是bucket输出。[E1、E4、E6]

{data_section}

## 3. 损失定义与口径

V是视觉特征，L是文本表示，A是归一化连续动作。模型预测干净表示，在速度空间计算平方误差：

```text
z = t*x + (1-t)*σ*ε
error = (pred_clean-x) / max(1-t, 0.05)
模态目标损失 = 有效目标位置上的mean(error²)
loss = {config['lambda_img']}*loss_V + {config['lambda_txt']}*loss_L + {config['lambda_action']}*loss_A
```

`loss_V/L/A`已含数据域占比，未乘模态权重；`loss_A_native`是单独的真实维度诊断，不能再加到总loss里。VQA回答监督L，动作策略监督A，目标/世界模型监督V，joint_va监督V+A；不是每条样本都同时生成三模态。[E4、E5、E7]

日志每{config['log_every']}更新步记录该步指标，**不是前{config['log_every']}步均值**。以下各窗口是{args.window}个记录点，不是连续{args.window}个更新步。裁剪前梯度范数大于裁剪阈值不表示裁剪失效。[E6]

## 4. 损失变化与稳定性

窗口：早期step{early[0]['step']}–{early[-1]['step']}，末期step{late[0]['step']}–{late[-1]['step']}，各{args.window}个记录点；V/L/A为未乘模态权重的日志均值，native/padding按各自维度独立归一化。[E2]

| 指标 | 早期均值 | 末期均值 | 降幅 |
|---|---:|---:|---:|
{chr(10).join(rows)}

{post_text} 不同日志点的样本、任务和噪声时间会变化，因此不能把短期波动直接归因为训练异常或模型退化。

![集群总loss及V/L/A三模态曲线](cluster-loss.png)

*普通线性坐标，纵轴从0开始；细线为原始记录，粗线为10点尾随均值。没有隐藏未下降的记录，也没有补造未保存的逐步loss。*

## 5. 保存、资源与能力边界

{checkpoint_text} **提供材料没有集群checkpoint成功回读的证据**，保存日志不等于回读验收。[E3]

峰值显存记录为allocated {max(row['peak_allocated_gib'] for row in records):.2f}GiB、reserved {max(row['peak_reserved_gib'] for row in records):.2f}GiB；这些是已记录的训练进程峰值，不是全部节点的资源审计。[E2]

{eta_text}

要判断是否真正学会去噪，仍需该集群模型在相同样本、噪声、时间和掩码下，对比原样返回加噪输入、常数均值及简单线性去噪等基准。真实动作维度应单独评分；无条件基准胜出或落后都不能替代验证集和闭环任务评测。

## 6. 下一步

1. {next_checkpoint_step}
2. 固定独立评估样本、噪声与时间，测集群V/L/A及真实动作维度相对基准的差异。
3. 补条件打乱消融、VQA验证分数和动作任务指标，再讨论能力与充分收敛。

上述为建议，本次没有执行新评估、改配置、启停任务或迁移数据。

## 7. 证据与复现

| ID | 来源 | 定位 |
|---|---|---|
{chr(10).join(evidence_rows)}

重算数值见[report-statistics.json](report-statistics.json)，输入摘要见[evidence-index.json](evidence-index.json)。生成器和校验器在仓库`.codex/skill/training-report/scripts/`，不在产物目录；命令与输入约定见该skill的SKILL.md。状态是上述观测时刻的快照，不冒充实时状态。
"""
    plot_losses(records, output / "cluster-loss.png", 10)
    for name, value in (("report-statistics.json", result), ("evidence-index.json", evidence)):
        (output / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    (output / "REPORT.md").write_text(report)
    return output / "REPORT.md"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--observation", type=Path, required=True)
    parser.add_argument("--data-observation", type=Path, help="Optional same-job startup data preparation summary")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--window", type=int, default=20)
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    print(build_report(args))


if __name__ == "__main__":
    main()
