# VQA 评测框架与扩展规范

本目录负责 `uflow` 的图像问答（VQA）与多模态理解评测。框架采用**模块化插件架构**，支持统一的数据读取、批量推理与自动化计分，便于持续扩展新的评测基准。

> **治理红线：** 历史实验结果与分析报告统一归档至 `docs/.report/<date>/<run-id>/`，不在本文件记录实验流水账。

---

## 1. 目标目录布局（模块化架构）

`evaluation/vqa/` 按“核心引擎”与“独立 Benchmark 插件”严格分层，新增评测集无需修改主调度逻辑：

```text
evaluation/vqa/
├── core/                       # 核心评测引擎（与具体数据集解耦）
│   ├── base.py                 # BaseBenchmark：probe、prompt、计分接口
│   ├── registry.py             # 自动注册中心（扫描并管理所有已注册 benchmark）
│   ├── runner.py               # 批量推理引擎（模型加载、协议路由、结果落盘）
│   ├── release.py              # JUICE safetensors 发布模型的推理适配
│   ├── metrics.py              # 复用项目的 VQA、选择题、POPE、MME 指标与收据评分
│   └── probes.py               # 离线构建 probe，复用 juice.eval.vqa_probes
├── benchmarks/                 # 独立 Benchmark 实现（一个评测集一个独立文件/目录）
│   ├── vqav2_n1000.py          # VQAv2 固定 1,000 题子集（不跑全量 val/test）
│   ├── okvqa.py                # OK-VQA
│   ├── vizwiz.py               # VizWiz
│   ├── pope.py                 # POPE（random / popular / adversarial 三组子集）
│   ├── mme.py                  # MME（MME-P / MME-C 双维度计分）
│   ├── gqa.py                  # GQA
│   ├── mmbench.py              # MMBench
│   ├── ai2d.py                 # AI2D
│   ├── mmmu.py                 # MMMU（30 学科单图多选）
│   ├── scienceqa_img.py        # ScienceQA（有图子集）
│   └── realworldqa.py          # RealWorldQA
├── analysis/                   # 独立分析工具（多 checkpoint 趋势对比、Head 诊断，非默认入口）
├── configs/                    # 自训练与发布模型推理参数、数据集路径
├── scripts/                    # 单卡顺序批量运行脚本
├── run.py                      # 统一 CLI：python -m evaluation.vqa.run
└── README.md                   # 本架构与扩展规范
```

---

## 2. 已接入的基准清单（11 项单图基准）

默认数据根目录（需存在 `TRANSFER_COMPLETED.json` 完成标记方可使用）：
`/horizon-bucket/robot_lab/users/yaoting.huang-labs/evaluation/vqa/reference_20261104_v1/`

| `--bench` 名称 | 数据划分 (Split) | 题数 | 核心指标 | 实现模块 |
| :--- | :--- | ---: | :--- | :--- |
| `vqav2_n1000` | val2014 固定子集 | 1,000 | VQA soft accuracy | `benchmarks/vqav2_n1000.py` |
| `okvqa` | val2014 | 5,028 | VQA soft accuracy | `benchmarks/okvqa.py` |
| `vizwiz` | val | 4,272 | VQA soft accuracy | `benchmarks/vizwiz.py` |
| `pope` | random/popular/adversarial | 9,000 | Accuracy, Precision/Recall/F1 | `benchmarks/pope.py` |
| `mme` | test | 2,374 | MME-P, MME-C | `benchmarks/mme.py` |
| `gqa` | testdev-balanced | 12,578 | Accuracy | `benchmarks/gqa.py` |
| `mmbench` | English dev | 3,837 | Letter accuracy | `benchmarks/mmbench.py` |
| `ai2d` | test | 3,084 | Letter accuracy | `benchmarks/ai2d.py` |
| `mmmu` | 30 学科 validation (单图) | 622 | Letter accuracy | `benchmarks/mmmu.py` |
| `scienceqa_img` | test (有图题) | 1,714 | Letter accuracy | `benchmarks/scienceqa_img.py` |
| `realworldqa` | test (多选题) | 427 | Letter accuracy | `benchmarks/realworldqa.py` |

---

## 3. 运行指南与推理协议

### 标准运行命令
调用方必须**显式指定 `--checkpoint`**（严禁默认加载历史权重），使用 `ParallelTextHead` 解码（无需图像 pixel decoder）：

```bash
BUNDLE=/horizon-bucket/robot_lab/users/yaoting.huang-labs/evaluation/vqa/reference_20261104_v1
test -f "$BUNDLE/TRANSFER_COMPLETED.json" || exit 1

# 1. 配置与参数预检（不占 GPU）
python -m evaluation.vqa.run \
  --checkpoint /path/to/checkpoint.pt --bench all --dry-run

# 2. 执行单卡正式评测（支持 --bench gqa,ai2d 指定子集）
CUDA_VISIBLE_DEVICES=0 python -m evaluation.vqa.run \
  --checkpoint /path/to/checkpoint.pt --bench all --weights ema_fast --batch 32
```

默认只评测 `vqav2_n1000`，batch 为 4；命令中的 batch 32 是显式覆盖。
目前分片按顺序执行，每个分片分别加载模型，并不实现多 GPU 并行调度。
`--dry-run` 仅打印配置和命令，不检查输入是否存在、不加载模型或创建结果。
自训练 checkpoint 配置位于 `configs/uflow.yaml`，发布模型配置位于
`configs/juice_release.yaml`，共享路径配置位于 `configs/environment.yaml`。
分片推理和评分由 `core/runner.py` 与 `core/metrics.py` 执行；离线准备 probe 使用 `python -m evaluation.vqa.core.probes`。

`vqav2_n1000` 默认只发送原始问题：推理时去掉冻结 probe 问题末尾已有的
`Answer the question using a single word or phrase.`。要复现历史短答提示词口径，
加 `--append-short-answer`（或在自有 profile 设置 `inference.append_short_answer: true`），
推理时确保末尾只出现一次；`--no-append-short-answer` 可覆盖 profile。两种设置共用同一批题目
和标注，不改 `text_canvas`、答案窗口或其他基准的提示词。运行与评分收据记录该设置，请勿混合两种口径的结果。

通过统一 CLI 直接运行发布模型时，需显式选择发布模型配置：

```bash
CUDA_VISIBLE_DEVICES=0 python -m evaluation.vqa.run \
  --config evaluation/vqa/configs/juice_release.yaml \
  --checkpoint /horizon-bucket/robot_lab/users/yaoting.huang-labs/juice_artifacts/language_reference/JUICE-2B-SigLIP2-Base_ea2ac702 \
  --bench vqav2_n1000 --weights ema_fast --batch 16
```

### 批量运行自训练和发布模型

`scripts/run_batch.sh` 顺序运行每个模型，目录使用 `juice_release` 配置，
文件使用 `uflow` 配置；不提交集群任务、不启动多卡。默认模型为本地
`JUICE-2B-SigLIP2-Base_ea2ac702` 发布目录，内含 60k `ema_fast` 权重。
该目录不含 text head，因此使用 `configs/environment.yaml` 指定的本地
`JUICE-2B-SigLIP2/text_head`，并在每个收据中记录该路径；它并非 Base 自带的 head。

```bash
# 默认 Base，先检查计划（不加载模型、不创建输出）
PYTHON=/path/to/python bash evaluation/vqa/scripts/run_batch.sh \
  --bench vqav2_n1000 --dry-run

# 在选定的一张卡上顺序评测 Base 和自训练 checkpoint
CUDA_VISIBLE_DEVICES=0 PYTHON=/path/to/python \
  bash evaluation/vqa/scripts/run_batch.sh \
  --checkpoint /horizon-bucket/robot_lab/users/yaoting.huang-labs/juice_artifacts/language_reference/JUICE-2B-SigLIP2-Base_ea2ac702 \
  --checkpoint /path/to/checkpoint_060000.pt \
  --bench vqav2_n1000 --weights ema_fast --batch 16 \
  --result-root /path/to/writable/results
```

也可使用 `--bench all` 或逗号分隔的基准名，及主入口的 `--probe-root`、
`--image-root`、`--device` 等参数。每个模型独立创建唯一结果目录，任一失败时
脚本停止；发布目录只有一个已导出的权重版本，`--weights` 必须与发布配置记录一致。
如需覆盖模型或数据路径、采样步数等，在自有配置文件中指定 `environment` 和
`inference`，并通过 `--config` 传给主入口；批量脚本中的该选项会应用于所有模型。

### 推理协议与输出契约
- **协议对齐：** 默认使用 `ema_fast`、16 步去噪、seed 0。`language_protocol=pre` 启用 question-only 前缀与 time-swap CFG 3；未记录协议的旧权重自动回退至 `separate_v1`（CFG 1，槽位 0）。旧权重不能只更换采样协议并视为等价修复。
- **结果落盘：** 输出优先级 `--result-root` > `UFLOW_EVAL_RESULT_ROOT` > `evaluation/.result/vqa/`（Git 已忽略，**严禁写回 bucket 或覆盖历史记录**）。
  - 目录结构：`<result_root>/<config>/<ckpt_name>/<timestamp_id>/`
  - 核心产物：`run.json`（运行配置）、`answers/<bench>.jsonl`（逐题原始预测与空答案诊断）、`metrics/<bench>.json`、`summary.json` 及 `COMPLETED.json`。同时保留 `answers/<bench>/shard*.json`、`diagnostics/<bench>/shard*.json` 和 `run.log`；失败时写 `FAILED.json`。
  - 统计口径：为兼容历史调用，`accuracy` 和 `full_set_accuracy` 保留 0–1 小数；`accuracy_percent`、`full_set_accuracy_percent` 分别给出乘 100 后的百分数。汇总中的 `value` 保持原口径，`value_percent` 给出百分数。MME-P/MME-C 使用各自分数，不转换为准确率。POPE 保留原有表格分数，另在 `pope` 中记录各组的二分类 accuracy、precision、recall、F1。
  - 收据按题目 ID 校验完整覆盖和重复项，并校验模型推理协议；不计算或比较 probe 哈希。

---

## 4. 开发规范：如何接入新 Benchmark

扩展新评测集时，严格遵循以下步骤与代码规范（参考 `.agent/instructions/engineering.md`）：

1. **创建独立插件文件：** 在 `evaluation/vqa/benchmarks/<new_bench>.py` 中继承 `BaseBenchmark`，用 `@register_benchmark("<new_bench>")` 注册。提供 `order` 和 `definition` 元数据（参照已有插件），并按需覆盖以下方法：
   - `load_probes(probe_root, image_root)`：默认读取 `probe_root/<bench>/probe_shard*.json`，图片路径保持相对 `image_root`。
   - `format_prompt(sample, *, append_short_answer=False)`：默认直接使用已发布 probe 的 `question`，多选题选项已包含在其中；短答提示词开关只由 VQAv2 插件处理。
   - `compute_metrics(predictions, references)`：调用 `core/metrics.py` 或实现该数据集特有的计分规则。
   - 如需 `annotations.json`，设置 `requires_annotations = True`；如汇总指标不是准确率，覆盖 `summary_value` 和 `format_metrics`。注册后重启进程即可发现插件，正常评测只读已准备的 probe，不自动下载或构建新数据。原始数据的构建器仍由 `juice.eval.vqa_probes` 管理。
2. **禁止过度防御与冗余哈希：**
   - 直接按路径读取数据，**严禁**编写自定义文件路径哈希、文件内容校验和或冗余的 `raise ValueError` 类型守卫。
   - 若数据来自 bucket，仅在入口处检查 `TRANSFER_COMPLETED.json` 是否存在。
3. **补充轻量级单测：**
   - 在仓库顶层 `tests/evaluation/vqa/` 添加针对新 benchmark 的 Prompt 构造与计分逻辑测试（使用内存假数据，不依赖真实图片或 GPU）：
   ```bash
   CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
     python -m unittest discover -s tests/evaluation/vqa -t .
   ```
