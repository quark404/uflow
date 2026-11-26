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
│   ├── sweep.py                # 多 checkpoint 常驻 worker 与扫表汇总
│   ├── cluster.py              # 多机 rank 映射、完成哨兵与集中评分
│   ├── manifest.py             # 冻结题集、双层身份与确定性工作块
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
│   ├── realworldqa.py          # RealWorldQA
│   ├── robospatial_home.py     # RoboSpatial-Home
│   ├── whatsup.py              # What'sUp
│   └── mmstar.py               # MMStar
├── native_probes.py             # 新增原生题集的离线冻结，不过滤长题
├── analysis/                   # 配对 CI、checkpoint 趋势与 Head/CFG 诊断
├── configs/                    # 自训练与发布模型推理参数、数据集路径
├── scripts/                    # 单卡顺序批量运行脚本
├── run.py                      # 统一 CLI：python -m evaluation.vqa.run
├── submit.py                   # 独立 VQA 集群预检与冻结提交
└── README.md                   # 本架构与扩展规范
```

---

## 2. 已接入的基准清单（14 项单图基准）

原有 11 集的默认数据根目录不变（需存在 `TRANSFER_COMPLETED.json`）：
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
| `robospatial_home` | compatibility / configuration / context | 350 | 二元准确率与 Context 掩码命中率 | `benchmarks/robospatial_home.py` |
| `whatsup` | Controlled A/B、COCO one/two、VG one/two | 4,958 | 选项准确率，分来源与空间关系 | `benchmarks/whatsup.py` |
| `mmstar` | val，6 大能力类别 | 1,500 | 严格选项字母准确率 | `benchmarks/mmstar.py` |

### 冻结原生题单与评测套餐

使用两个空间集的 LMDB 根目录和 MMStar 的原始 `mmstar.parquet`，在**独立可写目录**冻结 probe、原编码图片及 Context 掩码；不写入源目录，不截断、去重或丢弃题目。重复媒体在同一 probe 版本中只存一份，以编码图像 SHA-256 作为 `group_id`。

```bash
python -m evaluation.vqa.core.probes --bench robospatial_home --src "$ROBOSPATIAL_LMDB" --out "$NATIVE_PROBES"
python -m evaluation.vqa.core.probes --bench whatsup --src "$WHATSUP_LMDB" --out "$NATIVE_PROBES"
python -m evaluation.vqa.core.probes --bench mmstar --src "$MMSTAR_PARQUET" --out "$NATIVE_PROBES"

python -m evaluation.vqa.run --checkpoint /path/to/checkpoint.pt \
  --suite spatial --new-probe-root "$NATIVE_PROBES" --dry-run
```

`--new-probe-root`（或自有 profile 的 `new_probe_root`）只覆盖新增三集，默认 `evaluation/.result/vqa/prepared/phase2_v1`；`--probe-root`、`--image-root` 指向原有 11 集。跨节点和续评保持路径一致。`--suite NAME` 与 `--bench NAME` 的套餐别名等价；`--bench all` 选旧 11 集，显式 `full` 才选 14 集。套餐只决定选哪些集，不改变题单版本。

| 套餐 | 题数 | 内容 |
| :--- | ---: | :--- |
| `quick` | 1,777 | VQAv2 n1000、RealWorldQA、RoboSpatial-Home |
| `spatial` | 5,735 | RoboSpatial-Home、What'sUp、RealWorldQA |
| `paper_core` | 23,446（全长度题单 23,938） | VQAv2 n1000、MMStar、POPE、MME、MMBench、RoboSpatial-Home、What'sUp、RealWorldQA |
| `full` | 50,744（全长度题单 51,791） | 全部 14 集 |

- **RoboSpatial-Home**：冻结时保留完整原题；Context 推理提示只压缩重复的输出格式说明，保留定位要求及归一化坐标语义。使用完整画面缩放（不中心裁剪），每题得分为预测点落入参考掩码的比例；空或不合规坐标记 0。汇总报告原生三组分数与逐题等权总体分；Context 不用于二元 McNemar 检验。源文本坐标也可能与标注掩码不一致，评分以掩码为准。
- **What'sUp**：保留原有选项、题目和来源，只将推理提示的作答格式改为选项编号，完整选项文本也接受。`per_category` 报六组，`per_group` 单列 `controlled_ab`（820 题）、`coco`、`vg`，另报 `per_relation`。记录源 split、媒体来源与编码图像指纹；`controlled_ab` 不来自 COCO/VG，但不等同于已与任意训练语料做内容去重。
- **MMStar**：保留完整原题与所有选项，不从答案文本猜字母。默认分桶为长题保留完整答案窗口；`paper_core`、`full` 不必为了兼容 128 槽而删题。

### 重建全长度题单

使用 `--full` 在独立可写目录从原始数据构建，不需要 tokenizer，不按问题长度、参考答案长度或问答切分边界筛题。示例：

```bash
python -m evaluation.vqa.core.probes --bench mmbench --src "$RAW/MMBench/en" \
  --out "$FULL_PROBES" --full
python -m evaluation.vqa.core.probes --bench okvqa --src "$RAW/OK-VQA/data" \
  --images "$RAW/coco/val2014" --out "$FULL_PROBES" --full
python -m evaluation.vqa.run --checkpoint /path/to/checkpoint.pt --suite full \
  --full-probe-root "$FULL_PROBES" --new-probe-root "$NATIVE_PROBES"
```

`--full-probe-root`（profile 的 `full_probe_root`）对 MMBench、ScienceQA-IMG、AI2D、MMMU、OK-VQA、VizWiz 和 RealWorldQA 使用独立版本；选中的集缺少新版题单时不回退到历史版本。其余集继续用既有冻结题单，VQAv2 n1000 保持同一批题。MMMU 只覆盖单图 MCQ（805/900），RealWorldQA 只覆盖 MCQ（427/765）；`protocol_scope` 单列未覆盖原因。`full_set_accuracy` 仍是把未进入题单的题计错的历史指标，不代表已对这些题执行推理。历史发布目录不写入、不覆盖。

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

# 2. 每张可见卡一个常驻 worker（支持 --bench gqa,ai2d 指定子集）
python -m evaluation.vqa.run \
  --checkpoint /path/to/checkpoint.pt --bench all --weights ema_fast \
  --gpus auto --run-dir /path/to/new-results
```

默认只评测 `vqav2_n1000`，工作块 128 题。`--gpus auto` 使用全部**可见**卡；`--gpus 0,1` 则选择可见列表中的序号。每个有待办工作的 worker 只加载一次 checkpoint 和 text head，按统一编号处理跨 benchmark 工作块，不使用 DDP 或 NCCL。`--device cpu` 仅启用一个本地 worker。
`--dry-run` 只打印计划，不检查资产、不查询 GPU、不加载模型或创建结果。
自训练 checkpoint 配置位于 `configs/uflow.yaml`，发布模型配置位于
`configs/juice_release.yaml`，共享路径配置位于 `configs/environment.yaml`。
执行和评分由 `core/runner.py` 与 `core/metrics.py` 负责；离线准备 probe 使用 `python -m evaluation.vqa.core.probes`。发布 probe 文件的数量与 GPU 数不相关。

### 续评与多节点

```bash
# 例：先前的 8 卡单节点评测中断后，换两张可用卡补齐
python -m evaluation.vqa.run --checkpoint /path/to/checkpoint.pt --bench all \
  --run-dir /path/to/interrupted-results --gpus 0,1 --resume

# 多节点：每节点在同一共享可写目录运行，下例在各节点分别设置 NODE_RANK=0..N-1
python -m evaluation.vqa.run --checkpoint /path/to/checkpoint.pt --bench all \
  --run-dir /shared/new-results --gpus auto --num-nodes 2 --stage infer \
  --attempt-id first

# 等所有推理进程退出后，只在一个节点评分，无需加载模型
python -m evaluation.vqa.run --run-dir /shared/new-results --stage score
```

多节点的每个节点选择相同数量的本地卡；`--node-rank` 可覆盖 `NODE_RANK` 或 `GROUP_RANK`。每次启动都使用新的共享 `--attempt-id`；rank 0 一次性冻结待办块，其余节点使用同一份清单，不各自扫描正在增长的收据。旧 attempt 必须停完再启动续评，不要对同一 `run-dir` 启动两个重叠 attempt。续评需保持原 benchmark、模型与推理协议；`chunk_size` 以首次运行记录为准。有效块不重跑；缺块重分配；身份不符、覆盖不完整或意外出现的块报错，不被静默覆盖。单机 `--stage all` 在本地 worker 退出后评分。

默认 `per_question_v1` 根据 `(seed, benchmark, question_id)` 独立产生每题噪声，堆叠后以 `--batch`（默认 4）做真正的批量前向。换卡数不会改变块内 batch 边界；换 batch 大小不改变逐题噪声，但 BF16/SDPA 可能选择不同的内核，预测不保证逐位一致。因此同一 run 续评须保持 batch 大小。不承诺跨不同 GPU 架构、驱动或 Torch 版本逐位一致。复现旧收据才使用 `--rng-mode legacy_batch_offset`，它保留发布 probe 的旧分界和旧 batch offset 种子。

joint-QA 评测画布与 checkpoint 的训练画布独立。CLI 或 `inference` 配置支持：

- `--canvas-policy bucket`（默认）：按格式化后的问题 token 数加完整答案窗口，选择最小可容纳桶；默认 `128,256,512,768,1024`，可用 `--canvas-buckets` 调整。超出最大桶时在 worker 启动前报题号和所需槽数；显式 `--canvas-auto-extend` 可把超长题的所需槽数向上取整到 64 的倍数。
- `--canvas-policy fixed:768`：所有题固定用 768 槽，任何题超长则报错，不压缩答案窗口。
- `--canvas-policy legacy_128`：保留原版 128 槽和画布末端裁短答案窗口的语义，默认使用旧 RNG。复现原版还须选择历史题单、对应 batch/seed/提示词；例如 VQAv2 可加 `--batch 128 --append-short-answer`。

同桶题才会进入同一 chunk 和 batch。`run.json` 冻结逐题画布，`eval_identity` 记录策略、边界及答案窗口；改变策略的两个 run 默认不能做模型配对比较。`records/<bench>.jsonl` 记录 `canvas_bucket`、`prompt_tokens`，`metrics/<bench>.json` 的 `by_canvas_bucket` 报每桶题量和平均逐题得分。`separate_v1` 始终使用 checkpoint 画布，不使用 joint-QA 分桶。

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

### 常驻 GPU 扫表与集群预检

```bash
python -m evaluation.vqa.run --suite quick --new-probe-root "$NATIVE_PROBES" \
  --checkpoint step5k=/path/to/checkpoint_005000.pt \
  --checkpoint step15k=/path/to/checkpoint_015000.pt --run-dir /path/to/new-sweep --gpus auto

python -m evaluation.vqa.submit --dry-run --queue h20 --nodes 1 --gpus-per-node 2 \
  --run-name my-quick-eval --suite quick --new-probe-root "$NATIVE_PROBES" --stage-probes \
  --checkpoint /horizon-bucket/robot_lab/path/to/checkpoint_015000.pt
```

- `--checkpoints-file` 可替代重复的 `--checkpoint`，格式为 JSON 字符串数组，支持 `label=path` 和相对于列表文件的路径。一次扫表共用一个 profile（同为原生 checkpoint 或同为 release）。每卡按给定顺序运行；兼容的冻结视觉编码器、T5 和外部 head 只加载一次。每个标签有独立的 `run.json`、分片、`summary.json` 和 `COMPLETED.json`；相同扫表加 `--resume` 仅补跑缺失块。`sweep_summary.json` / `sweep_summary.md` 按套餐列出各基准分数，不将 MME 分值和准确率混为一个平均数。
- `--queue` 接受 `h20`、`h20-bj`、`5090`、`5090-bj` 或完整队列名。单机直接评分；多机每节点只推理，rank 0 等待本次 attempt 的 `nodes/<attempt>/node_<rank>.done.json` 后集中评分，发现 `.failed.json` 立即退出。`/job_data/uflow/vqa/<run_name>` 必须在各节点可读写且共享；`--allow-jfs` 仅声明依赖已经由平台提供的只读挂载，不会申请或创建挂载。
- 5090 队列（含 `5090-bj` 和 `project-5090-*`）默认使用 `docker.hobot.cc/imagesys/starvla-robotwin:20260806` 运行 VQA 评测。需要更换镜像时，用 `--image` 显式指定，并在 `--dry-run` 回执中确认 `image` 字段。
- 提交器 `--dry-run` 不调用 AIDI、不探测 GPU，也不要求本机有 `/job_data`。它核查真实题单、媒体、画布与权重，并冻结 rank 分配。作业容器在推理前检查 `/job_data` 的可写性；rank 0 为新评测独占创建结果目录，或者在 `--resume` 下验证现有 sweep。没有在本地检查过续评数据时，预检只报告待补跑块数的上限。
- `--stage-probes` 将选中的本地新题单、图片及评分掩码放入私有上传附件，旧 Bucket 题单保持只读引用。推理代码从 Git 提取，容器启动入口作为独立附件冻结。`--job-data-mirror` 和 `--preview-worktree` 仅用于本地演练；正式提交用标准预检并运行 `python -m evaluation.vqa.submit --execute <preflight-dir>`。冻结文件与脱敏 `accepted_job.json` 默认为 `~/uflow-operations/<run_name>/`，未提交时回执为 `submitted: false`。

### 推理协议与输出契约
- **协议对齐：** 默认使用 `ema_fast`、16 步去噪、seed 0。`language_protocol=pre` 启用 question-only 前缀与 time-swap CFG 3；未记录协议的旧权重自动回退至 `separate_v1`（CFG 1，槽位 0）。旧权重不能只更换采样协议并视为等价修复。
- **结果落盘：** `--run-dir` 指定精确目录；否则在 `--result-root` > `UFLOW_EVAL_RESULT_ROOT` > `evaluation/.result/vqa/` 下创建 `<config>/<ckpt_name>/<timestamp_id>/`。严禁写回 Bucket。
  - `run.json` 冻结 `eval_identity`（题目/标注指纹、Prompt、步骤、实际 CFG、RNG/seed、视觉协议、评分版本）与 `model_identity`（模型路径、权重 variant、head、架构及资产 stat）。指纹只覆盖 probe 元数据，不扫描图片或 checkpoint 内容；版本化图片必须保持只读。
  - `attempts/<id>/` 存待办清单、worker 日志及节点失败状态；`chunks/*.json` 是原子写入的推理收据。评分生成 `answers/<bench>.jsonl`、`records/<bench>.jsonl`、`metrics/<bench>.json`、`summary.json`；全部完成才写 `COMPLETED.json`。
  - 统计口径：为兼容历史调用，`accuracy` 和 `full_set_accuracy` 保留 0–1 小数；`accuracy_percent`、`full_set_accuracy_percent` 分别给出乘 100 后的百分数。汇总中的 `value` 保持原口径，`value_percent` 给出百分数。MME-P/MME-C 使用各自分数，不转换为准确率。POPE 保留原有表格分数，另在 `pope` 中记录各组的二分类 accuracy、precision、recall、F1。
  - `records` 统一输出 `question_id` / `score` / `correct` / `group_id` / `category` / `prediction` / `parse_status`。软分 `correct=null`；`filtered` 单列计数，不进入配对。MME 总分仍按原 Accuracy+ 协议；逐题记录是单题正确率。

### 同题配对对比

```bash
python -m evaluation.vqa.analysis.compare /results/model-a /results/model-b \
  --bench vqav2_n1000,ai2d --output-dir /results/paired-a-vs-b
```

输出 `comparison.md` 和 `comparison.json`。默认拒绝不同 `eval_identity`（含步数、CFG、Prompt 与 RNG）；显式 `--allow-protocol-diff` 会标为**协议对照**，不能当成模型收益。每个 benchmark 在共同题 ID 上报告 B−A，并按图像/场景聚类做配对 bootstrap（默认 2,000 次），附子类表；二元任务另报精确和连续性校正 McNemar p 值。历史缺双层身份的目录不会被推断为当前协议。

---

## 4. 开发规范：如何接入新 Benchmark

扩展新评测集时，严格遵循以下步骤与代码规范（参考 `.agent/instructions/engineering.md`）：

1. **创建独立插件文件：** 在 `evaluation/vqa/benchmarks/<new_bench>.py` 中继承 `BaseBenchmark`，用 `@register_benchmark("<new_bench>")` 注册。提供 `order` 和 `definition` 元数据（参照已有插件），并按需覆盖以下方法：
   - `load_probes(probe_root, image_root)`：默认读取 `probe_root/<bench>/probe_shard*.json`，图片路径保持相对 `image_root`。
   - `format_prompt(sample, *, append_short_answer=False)`：默认直接使用已发布 probe 的 `question`，多选题选项已包含在其中；短答提示词开关只由 VQAv2 插件处理。
   - `compute_metrics(predictions, references)`：调用 `core/metrics.py` 或实现该数据集特有的计分规则。
   - 如需 `annotations.json`，设置 `requires_annotations = True`；如汇总指标不是准确率，覆盖 `summary_value` 和 `format_metrics`。注册后重启进程即可发现插件，正常评测只读已准备的 probe，不自动下载或构建新数据。原始数据的构建器仍由 `juice.eval.vqa_probes` 管理。
2. **身份和输入校验集中在执行器：**
   - 插件不添加独立哈希或固定 GPU 分片数。执行器绑定冻结题、标注和丢弃清单，并在发布入口检查 `TRANSFER_COMPLETED.json`；不做媒体全量回读。
3. **补充轻量级单测：**
   - 在仓库顶层 `tests/evaluation/vqa/` 添加针对新 benchmark 的 Prompt 构造与计分逻辑测试（使用内存假数据，不依赖真实图片或 GPU）：
   ```bash
   CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
     python -m unittest discover -s tests/evaluation/vqa -t .
   ```
